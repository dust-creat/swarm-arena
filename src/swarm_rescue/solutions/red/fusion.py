# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Bounded, source-preserving map gossip through public communicator messages."""

from dataclasses import dataclass
from itertools import islice
import hashlib
import math
import struct
import zlib

import numpy as np


@dataclass(frozen=True)
class TileSnapshot:
    source: int
    tile: tuple
    version: int
    wall_shape: tuple
    wall_bytes: bytes
    nav_shape: tuple
    nav_log_bytes: bytes
    nav_obs_bytes: bytes
    epoch: int = 0

    @property
    def byte_size(self):
        return len(self.wall_bytes) + len(self.nav_log_bytes) + len(self.nav_obs_bytes) + 96


@dataclass(frozen=True)
class SourceState:
    source: int
    generation: int
    step: int
    tile_count: int
    digest: bytes
    pending_tiles: int
    terminal: bool
    epoch: int = 0
    epoch_tiles: bytes = b''


class MapFusion:
    """A newer source tile replaces its predecessor, including withdrawn walls.

    Snapshots contain compressed immutable bytes, never mapper arrays. Repeated
    forwarding does not create new evidence. Known peer versions prioritize
    missing tiles; round-robin retransmission recovers from dropped messages.
    """

    MAX_MESSAGE_BYTES = 24 * 1024
    MAX_SEND_TILES = 4
    MAX_RECEIVE_MESSAGES = 32
    MAX_RECEIVE_TILES = 16
    MAX_RECEIVE_BYTES = 96 * 1024
    MAX_DIGEST_ENTRIES = 64
    MAX_SEND_CANDIDATES = 32
    MAX_PEER_DIGEST_ENTRIES = 512

    def __init__(self, identifier, team_size, size, tile_size=64, resolution=8):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self.size = tuple(int(v) for v in size)
        self.tile_size, self.resolution = int(tile_size), int(resolution)
        if (self.team_size <= 0 or not 0 <= self.identifier < self.team_size
                or min(self.size) <= 0 or self.tile_size <= 0
                or self.resolution <= 0 or self.tile_size % self.resolution):
            raise ValueError("Invalid team or map geometry")
        self.tile_rows = math.ceil(self.size[1] / self.tile_size)
        self.tile_cols = math.ceil(self.size[0] / self.tile_size)
        self._tiles = {}
        self._keys = []
        # Cached observation unions, invalidated by accepted tile versions only.
        coarse_shape = (math.ceil(self.size[1] / self.resolution),
                        math.ceil(self.size[0] / self.resolution))
        self._coverage_all = np.zeros(coarse_shape, bool)
        self._coverage_peers = np.zeros(coarse_shape, bool)
        self._coverage_dirty = set()
        self._observed_tiles = {}
        self._source_counts = [0] * self.team_size
        self._source_digests = [0] * self.team_size
        self._states = {}
        self._generation = 0
        self._cache_bytes = 0
        self._peer_cursor = 0
        self._step = 0
        self._cursor = 0
        self._receive_cursor = 0
        self.rejected = 0
        self.sent_tiles = 0
        self.received_tiles = 0
        self.received_bytes = 0
        self._source_transforms = {}
        self._requested_transforms = {}
        self._transform_epochs = None
        self._epoch = 0
        self._active_epochs = {}
        self._pending_epochs = {}
        self._active_transform_epochs = {}
        self._epoch_tiles = None
        self._manifest_blob = None
        self._manifest_cache = {}

    @property
    def active_epochs(self):
        return dict(self._active_epochs)

    def begin_epoch(self, epoch, tiles=None):
        if type(epoch) is not int or not self._epoch < epoch <= 2**63-1:
            raise ValueError('Owner epoch must increase')
        self._epoch = epoch
        self._active_epochs[self.identifier] = epoch
        self._manifest_blob = None
        if tiles is not None:
            self._epoch_tiles = set(tiles)
            for tile in self._epoch_tiles:
                self._shapes(tile)
            self._drop_source_outside(self.identifier, self._epoch_tiles)
        else:
            self._epoch_tiles = None
        self._generation += 1

    def _drop_source_outside(self, source, allowed):
        for key in [key for key in self._tiles if key[0] == source and key[1] not in allowed]:
            snapshot = self._tiles.pop(key)
            self._source_digests[source] ^= self._version_hash(snapshot)
            self._source_counts[source] -= 1
            self._cache_bytes -= snapshot.byte_size
            self._observed_tiles.pop(key,None)
            self._coverage_dirty.add(key[1])
        self._keys = [key for key in self._keys if key in self._tiles]

    def _manifest(self):
        if self._epoch_tiles is None:
            return b''
        if self._manifest_blob is not None:
            return self._manifest_blob
        bits = np.zeros(self.tile_rows*self.tile_cols,bool)
        for r,c in self._epoch_tiles:
            bits[r*self.tile_cols+c] = True
        # Prefix distinguishes an empty source from the legacy full-grid manifest.
        self._manifest_blob = b'\x01'+np.packbits(bits).tobytes()
        return self._manifest_blob

    def _expected_tiles(self, source, epoch):
        state = self._states.get(source)
        cached = self._manifest_cache.get(source)
        blob = b'' if state is None or state.epoch != epoch else state.epoch_tiles
        if cached is not None and cached[:2] == (epoch,blob):
            return cached[2]
        if state is None or state.epoch != epoch or not state.epoch_tiles:
            result = {(r,c) for r in range(self.tile_rows) for c in range(self.tile_cols)}
        else:
            bits = np.unpackbits(np.frombuffer(state.epoch_tiles[1:],dtype=np.uint8))
            result = {(int(i)//self.tile_cols,int(i)%self.tile_cols)
                      for i in np.flatnonzero(bits[:self.tile_rows*self.tile_cols])}
        self._manifest_cache[source] = (epoch,blob,result)
        return result

    def _activate_transforms(self):
        active = {}
        versions = {}
        for source, pose in self._requested_transforms.items():
            if (self._transform_epochs is None or
                    self._active_epochs.get(source, 0) == self._transform_epochs.get(source, 0)):
                active[source] = pose
                versions[source] = self._active_epochs.get(source, 0)
            elif (source in self._source_transforms and self._active_transform_epochs.get(source)
                  == self._active_epochs.get(source, 0)):
                active[source] = self._source_transforms[source]
                versions[source] = self._active_transform_epochs[source]
        self._source_transforms = active
        self._active_transform_epochs = versions

    def set_source_transforms(self, transforms, epochs=None):
        """Validated peer-world to local-world transforms, not fused pose fixes."""
        checked = {}
        for source, pose in transforms.items():
            value = np.asarray(pose, float)
            if (type(source) is not int or not 0 <= source < self.team_size
                    or source == self.identifier or value.shape != (3,)
                    or not np.isfinite(value).all()):
                raise ValueError('Invalid map source transform')
            checked[source] = value.copy()
        if epochs is not None and any(type(v) is not int or not 0 <= v <= 2**63-1 for v in epochs.values()):
            raise ValueError('Invalid transform epochs')
        self._requested_transforms = checked
        self._transform_epochs = None if epochs is None else dict(epochs)
        self._activate_transforms()

    @staticmethod
    def _version_hash(snapshot):
        data = struct.pack("!IIIQQ", snapshot.source, *snapshot.tile, snapshot.version, snapshot.epoch)
        return int.from_bytes(hashlib.sha256(data).digest(), "big")

    def _remember(self, snapshot, observed):
        key = (snapshot.source, snapshot.tile)
        previous = self._tiles.get(key)
        if previous is None:
            self._keys.append(key)
            self._source_counts[snapshot.source] += 1
        else:
            self._source_digests[snapshot.source] ^= self._version_hash(previous)
            self._cache_bytes -= previous.byte_size
        self._source_digests[snapshot.source] ^= self._version_hash(snapshot)
        self._cache_bytes += snapshot.byte_size
        self._tiles[key] = snapshot
        self._observed_tiles[key] = observed
        self._coverage_dirty.add(snapshot.tile)

    def advertise_local_state(self, step, pending_tiles=0, terminal=False):
        pending_tiles = int(pending_tiles)
        if not 0 <= pending_tiles <= self.tile_rows * self.tile_cols:
            raise ValueError("Invalid pending tile count")
        self._step = int(step)
        state = SourceState(self.identifier, self._generation, self._step,
                            self._source_counts[self.identifier],
                            self._source_digests[self.identifier].to_bytes(32, "big"),
                            pending_tiles, bool(terminal and pending_tiles == 0), self._epoch, self._manifest())
        self._states[self.identifier] = state
        return state

    def _receive_states(self, payload):
        states = payload.get("states", ())
        if not isinstance(states, tuple):
            return
        for state in states[:self.team_size]:
            if (type(state) is not SourceState or type(state.source) is not int
                    or not 0 <= state.source < self.team_size
                    or type(state.generation) is not int or not 0 <= state.generation <= 2 ** 63 - 1
                    or type(state.step) is not int or not 0 <= state.step <= 2 ** 63 - 1
                    or type(state.tile_count) is not int or not 0 <= state.tile_count <= 2 ** 63 - 1
                    or type(state.pending_tiles) is not int or not 0 <= state.pending_tiles <= 2 ** 63 - 1
                    or max(state.tile_count, state.pending_tiles) > self.tile_rows * self.tile_cols
                    or type(state.digest) is not bytes or len(state.digest) != 32
                    or type(state.terminal) is not bool or state.terminal and state.pending_tiles):
                self.rejected += 1
                continue
            if type(state.epoch) is not int or not 0 <= state.epoch <= 2**63-1:
                self.rejected += 1
                continue
            if (type(state.epoch_tiles) is not bytes or state.epoch_tiles and
                    (len(state.epoch_tiles) != 1+math.ceil(self.tile_rows*self.tile_cols/8)
                     or state.epoch_tiles[0] != 1)):
                self.rejected += 1
                continue
            if state.source == self.identifier:
                continue  # A normal relay loop does not make our own state invalid.
            previous = self._states.get(state.source)
            if previous is None or (state.generation, state.step) > (previous.generation, previous.step):
                self._states[state.source] = state
                if state.epoch > self._active_epochs.get(state.source,0) and not self._expected_tiles(state.source,state.epoch):
                    self._drop_source_outside(state.source,set())
                    self._active_epochs[state.source] = state.epoch
                    self._pending_epochs.pop(state.source,None)
                    self._activate_transforms()

    def _shapes(self, tile):
        if (not isinstance(tile, tuple) or len(tile) != 2
                or any(type(v) is not int for v in tile)):
            raise ValueError("Invalid tile index")
        row, col = tile
        if not (0 <= row < self.tile_rows and 0 <= col < self.tile_cols):
            raise ValueError("Tile outside map")
        h = min(self.tile_size, self.size[1] - row * self.tile_size)
        w = min(self.tile_size, self.size[0] - col * self.tile_size)
        return (h, w), (math.ceil(h / self.resolution), math.ceil(w / self.resolution))

    @staticmethod
    def _decode(blob, shape, dtype):
        count = math.prod(shape)
        if type(blob) is not bytes or len(blob) > 8192:
            raise ValueError("Invalid compressed tile")
        decoder = zlib.decompressobj()
        raw = decoder.decompress(blob, count + 1)
        if len(raw) != count or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid expanded tile size")
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    def _validate(self, snapshot):
        if (type(snapshot) is not TileSnapshot or type(snapshot.source) is not int
                or not 0 <= snapshot.source < self.team_size
                or type(snapshot.version) is not int
                or not 0 <= snapshot.version <= 2 ** 63 - 1
                or type(snapshot.epoch) is not int or not 0 <= snapshot.epoch <= 2**63-1):
            raise ValueError("Invalid source/version")
        wall_shape, nav_shape = self._shapes(snapshot.tile)
        if snapshot.wall_shape != wall_shape or snapshot.nav_shape != nav_shape:
            raise ValueError("Tile shape disagrees with map")
        wall = self._decode(snapshot.wall_bytes, wall_shape, np.uint8)
        logs = self._decode(snapshot.nav_log_bytes, nav_shape, np.int8)
        observed = self._decode(snapshot.nav_obs_bytes, nav_shape, np.uint8)
        if wall.max() > 120 or logs.min() < -8 or logs.max() > 8 or observed.max() > 1:
            raise ValueError("Evidence outside bounds")
        return observed.astype(bool)

    def publish_local(self, tile, version, wall_support, log_odds, observed):
        tile = tuple(tile)
        wall_shape, nav_shape = self._shapes(tile)
        if self._epoch_tiles is not None and tile not in self._epoch_tiles:
            # A sparse epoch manifest defines omitted blocks as empty. A newly
            # observed tile extends the manifest before publication.
            if not np.any(wall_support) and not np.any(observed):
                return False
            self._epoch_tiles.add(tile)
            self._manifest_blob = None
        wall = np.asarray(wall_support)
        logs = np.asarray(log_odds)
        obs = np.asarray(observed)
        if wall.shape != wall_shape or logs.shape != nav_shape or obs.shape != nav_shape:
            raise ValueError("Publish tile arrays must match tile geometry")
        if not np.isfinite(wall).all() or not np.isfinite(logs).all():
            raise ValueError("Publish evidence must be finite")
        snapshot = TileSnapshot(
            self.identifier, tile, int(version), wall_shape,
            zlib.compress(np.rint(np.clip(wall, 0, 30) * 4).astype(np.uint8).tobytes()),
            nav_shape,
            zlib.compress(np.rint(np.clip(logs, -8, 8)).astype(np.int8).tobytes()),
            zlib.compress(obs.astype(bool).astype(np.uint8).tobytes()), self._epoch)
        observed = self._validate(snapshot)
        key = (self.identifier, tile)
        previous = self._tiles.get(key)
        if previous is None or (snapshot.epoch, snapshot.version) > (previous.epoch, previous.version):
            self._remember(snapshot, observed)
            self._generation += 1
            self.advertise_local_state(self._step)
            return True
        return False

    @staticmethod
    def _payload(message):
        if not isinstance(message, dict):
            return None
        payload = message.get("fusion", message)
        return payload if isinstance(payload, dict) and payload.get("protocol") == "red-map-v1" else None

    def receive(self, messages, step):
        self._step = int(step)
        accepted, examined, byte_count = 0, 0, 0
        messages = list(islice(iter(messages), self.MAX_RECEIVE_MESSAGES))
        if messages:
            offset = self._receive_cursor % len(messages)
            messages = messages[offset:] + messages[:offset]
            self._receive_cursor += 1
        for message in messages:
            payload = self._payload(message)
            if payload is None or not isinstance(payload.get("tiles"), tuple):
                continue
            self._receive_states(payload)
            for snapshot in payload["tiles"]:
                if examined >= self.MAX_RECEIVE_TILES:
                    return accepted
                examined += 1
                try:
                    if type(snapshot) is not TileSnapshot:
                        raise ValueError("Invalid snapshot")
                    byte_count += snapshot.byte_size
                    if byte_count > self.MAX_RECEIVE_BYTES:
                        return accepted
                    if snapshot.source == self.identifier:
                        continue  # Local mapper owns this source; loops cannot overwrite it.
                    # Shape and compressed evidence were checked on first adoption.
                    # Same/older versions cannot contribute again, so skip decompression.
                    if (type(snapshot.source) is not int or not 0 <= snapshot.source < self.team_size
                            or type(snapshot.version) is not int or not 0 <= snapshot.version <= 2 ** 63 - 1
                            or type(snapshot.epoch) is not int or not 0 <= snapshot.epoch <= 2**63-1):
                        raise ValueError("Invalid source/version")
                    self._shapes(snapshot.tile)
                    key = (snapshot.source, snapshot.tile)
                    active = self._active_epochs.get(snapshot.source, 0)
                    if snapshot.epoch < active:
                        continue
                    if snapshot.epoch > active:
                        expected_tiles = self._expected_tiles(snapshot.source,snapshot.epoch)
                        if snapshot.tile not in expected_tiles:
                            continue
                        pending = self._pending_epochs.get(snapshot.source)
                        if pending is not None and snapshot.epoch < pending[0]:
                            continue
                        if pending is None or snapshot.epoch > pending[0]:
                            pending = (snapshot.epoch, {})
                            self._pending_epochs[snapshot.source] = pending
                        previous = pending[1].get(snapshot.tile)
                        if previous is not None and snapshot.version <= previous[0].version:
                            continue
                        observed = self._validate(snapshot)
                        pending[1][snapshot.tile] = (snapshot, observed)
                        accepted += 1
                        self.received_tiles += 1
                        self.received_bytes += snapshot.byte_size
                        if expected_tiles.issubset(pending[1]):
                            self._drop_source_outside(snapshot.source,expected_tiles)
                            for tile_snapshot, tile_observed in pending[1].values():
                                self._remember(tile_snapshot, tile_observed)
                            self._active_epochs[snapshot.source] = snapshot.epoch
                            del self._pending_epochs[snapshot.source]
                            self._activate_transforms()
                        continue
                    previous = self._tiles.get(key)
                    if previous is not None and snapshot.version <= previous.version:
                        continue
                    observed = self._validate(snapshot)
                    if previous is None or snapshot.version > previous.version:
                        self._remember(snapshot, observed)
                        accepted += 1
                        self.received_tiles += 1
                        self.received_bytes += snapshot.byte_size
                except (ValueError, TypeError, zlib.error):
                    self.rejected += 1
        return accepted

    def make_payload(self, step, peer_messages=(), preferred_peer=None):
        self._step = int(step)
        if self.identifier not in self._states:
            self.advertise_local_state(step)
        # Validated pending generations may be relayed/acknowledged before
        # activation, but never rendered. This also supports multihop delivery.
        snapshots = dict(self._tiles)
        for source, (_, tiles) in self._pending_epochs.items():
            snapshots.update({(source,tile): data[0] for tile,data in tiles.items()})
        keys = list(snapshots) if self._pending_epochs else self._keys
        count = len(keys)
        offset = self._cursor % max(1, count)
        digest_keys = [keys[(offset + index) % count]
                       for index in range(min(count, self.MAX_DIGEST_ENTRIES))]
        versions = tuple((source, tile[0], tile[1], snapshots[(source, tile)].version)
                         for source, tile in digest_keys)
        peers = list(islice(iter(peer_messages), self.MAX_RECEIVE_MESSAGES))
        if peers:
            peer_offset = self._peer_cursor % len(peers)
            peers = peers[peer_offset:] + peers[:peer_offset]
            self._peer_cursor += 1
        peer_versions, preferred_versions, remaining = [], None, self.MAX_PEER_DIGEST_ENTRIES
        for message in peers:
            payload = self._payload(message)
            if payload is None or not isinstance(payload.get("versions"), tuple):
                continue
            digest = {}
            for entry in payload["versions"][:min(self.MAX_DIGEST_ENTRIES, remaining)]:
                remaining -= 1
                if (isinstance(entry, tuple) and len(entry) == 4
                        and type(entry[0]) is int and type(entry[1]) is int
                        and type(entry[2]) is int and type(entry[3]) is int):
                    digest[(entry[0], (entry[1], entry[2]))] = entry[3]
            peer_versions.append(digest)
            if (type(preferred_peer) is int and isinstance(message, dict)
                    and message.get("identifier") == preferred_peer):
                preferred_versions = digest
            if remaining <= 0:
                break
        states = tuple(self._states[source] for source in sorted(self._states))
        byte_count = 64 + len(versions) * 32 + sum(128+len(state.epoch_tiles) for state in states)
        candidates = [keys[(offset + index) % count]
                      for index in range(min(count, self.MAX_SEND_CANDIDATES))]
        # The fixed candidate window rotates even when everything is acknowledged.
        # Prioritization is bounded, and a missing tail cannot starve forever.
        if peer_versions:
            if preferred_versions is not None:
                # During final synchronization, first send versions the elected
                # submitter is missing.  The message is still broadcast, so this
                # only changes priority and cannot starve the rest of the fleet.
                candidates.sort(key=lambda key: (
                    preferred_versions.get(key, -1) >= snapshots[key].version,
                    all(peer.get(key, -1) >= snapshots[key].version for peer in peer_versions),
                ))
            else:
                candidates.sort(key=lambda key: all(peer.get(key, -1) >= snapshots[key].version
                                                    for peer in peer_versions))
        selected = []
        for key in candidates:
            snapshot = snapshots[key]
            if byte_count + snapshot.byte_size <= self.MAX_MESSAGE_BYTES:
                selected.append(snapshot)
                byte_count += snapshot.byte_size
            if len(selected) >= self.MAX_SEND_TILES:
                break
        self._cursor = (offset + max(1, min(count, self.MAX_SEND_TILES))) % max(1, count)
        self.sent_tiles += len(selected)
        return {"protocol": "red-map-v1", "tiles": tuple(selected),
                "versions": versions, "states": states}

    def source_status(self, step=None, max_age=64):
        step = self._step if step is None else int(step)
        result = []
        for source in range(self.team_size):
            state = self._states.get(source)
            if state is None:
                result.append({"source": source, "published_complete": False,
                               "complete": False, "terminal_complete": False,
                               "stale": True, "state_step": None,
                               "received_tiles": self._source_counts[source]})
                continue
            match = (self._source_counts[source] == state.tile_count
                     and self._source_digests[source].to_bytes(32, "big") == state.digest)
            stale = step < state.step or step - state.step > max_age
            complete = match and state.pending_tiles == 0 and not stale
            result.append({"source": source, "published_complete": bool(match),
                           "complete": bool(complete),
                           "terminal_complete": bool(complete and state.terminal),
                           "stale": bool(stale), "state_step": state.step,
                           "received_tiles": self._source_counts[source],
                           "published_tiles": state.tile_count,
                           "pending_tiles": state.pending_tiles})
        return tuple(result)

    def estimate_transfer_steps(self, peer_messages=()):
        """Best-case tile transmissions for currently advertised missing versions.

        Partial/absent digests conservatively count unlisted versions as missing.
        This is a scheduling estimate, not an acknowledgement or a network-delay
        bound: disconnection, packet loss and rotation can require more steps.
        """
        peer_versions = []
        remaining = self.MAX_PEER_DIGEST_ENTRIES
        for message in islice(iter(peer_messages), self.MAX_RECEIVE_MESSAGES):
            payload = self._payload(message)
            if payload is None or not isinstance(payload.get("versions"), tuple):
                continue
            digest = {}
            for entry in payload["versions"][:min(remaining, self.MAX_DIGEST_ENTRIES)]:
                remaining -= 1
                if (isinstance(entry, tuple) and len(entry) == 4
                        and type(entry[0]) is int and type(entry[1]) is int
                        and type(entry[2]) is int and type(entry[3]) is int):
                    digest[(entry[0], (entry[1], entry[2]))] = entry[3]
            peer_versions.append(digest)
            if remaining <= 0:
                break
        missing = sum(not peer_versions or any(peer.get(key, -1) < snapshot.version
                                              for peer in peer_versions)
                      for key, snapshot in self._tiles.items())
        return math.ceil(missing / self.MAX_SEND_TILES)

    def _source_arrays(self, source, local=None):
        w, h = self.size
        wall = np.zeros((h, w), np.float32)
        logs = np.zeros((math.ceil(h / self.resolution), math.ceil(w / self.resolution)), np.float32)
        observed = np.zeros(logs.shape, bool)
        # The live mapper replaces all three local fields. Decoding its older
        # published tiles would only fill arrays that are immediately overwritten.
        if (local is not None and source == self.identifier
                and hasattr(local, "log_odds") and hasattr(local, "observed")):
            latest = np.asarray(getattr(local, "wall_support", local))
            if latest.shape != wall.shape:
                raise ValueError("Local wall map shape disagrees with map")
            wall[:] = np.clip(latest, 0, 30)
            logs[:] = local.log_odds
            observed[:] = local.observed
            return wall, logs, observed
        for (origin, (row, col)), snapshot in self._tiles.items():
            if origin != source:
                continue
            top, left = row * self.tile_size, col * self.tile_size
            nh, nw = snapshot.nav_shape
            nr, nc = top // self.resolution, left // self.resolution
            wh, ww = snapshot.wall_shape
            wall[top:top + wh, left:left + ww] = self._decode(snapshot.wall_bytes, snapshot.wall_shape, np.uint8) / 4
            logs[nr:nr + nh, nc:nc + nw] = self._decode(snapshot.nav_log_bytes, snapshot.nav_shape, np.int8)
            observed[nr:nr + nh, nc:nc + nw] = self._observed_tiles[(origin, (row, col))]
        if local is not None and source == self.identifier:
            latest = np.asarray(getattr(local, "wall_support", local))
            if latest.shape != wall.shape:
                raise ValueError("Local wall map shape disagrees with map")
            wall[:] = np.clip(latest, 0, 30)
            if hasattr(local, "log_odds") and hasattr(local, "observed"):
                logs[:] = local.log_odds
                observed[:] = local.observed
        return wall, logs, observed

    def submission_support(self, local_mapper_or_local_wall=None):
        """Return fused fine-resolution wall confidence before thresholding.

        This is still built exclusively from source-preserving public map gossip.
        Exposing the confidence field lets the final submission pass distinguish
        a well-supported wall center from low-confidence localization halos.
        """
        w, h = self.size
        support = np.zeros((h, w), np.float32)
        sources = {source for source, _ in self._tiles}
        if local_mapper_or_local_wall is not None:
            sources.add(self.identifier)
        for source in sorted(sources):
            wall, logs, observed = self._source_arrays(source, local_mapper_or_local_wall)
            # Only strongly observed free cells contradict another source's wall.
            # A source's own latest fine map already incorporates its free rays.
            penalty = np.where(observed & (logs <= -3), np.minimum(-logs / 4, 2), 0)
            fine_penalty = np.repeat(np.repeat(penalty, self.resolution, axis=0), self.resolution, axis=1)[:h, :w]
            # wall is a private float32 buffer; subtract in place with the
            # same predicate and source order, avoiding two fine-map temporaries.
            np.subtract(wall, fine_penalty, out=wall, where=~(wall > 0))
            if source in self._source_transforms:
                from .slam_navigation import warp_grid
                wall = warp_grid(wall, self._source_transforms[source], self.size,
                                 1., y_down=True, pixel_centres=False)
            support += wall
        np.clip(support, 0, 30, out=support)
        return support

    def submission_grid(self, local_mapper_or_local_wall=None):
        return (self.submission_support(local_mapper_or_local_wall) >= 2.5).astype(np.uint8)

    def _refresh_coverage(self):
        # Rebuild only coordinates whose accepted version changed. Rebuilding
        # (rather than permanently OR-ing) also handles withdrawn observations.
        for row, col in self._coverage_dirty:
            _, (nh, nw) = self._shapes((row, col))
            nr = row * self.tile_size // self.resolution
            nc = col * self.tile_size // self.resolution
            peer = self._coverage_peers[nr:nr + nh, nc:nc + nw]
            peer.fill(False)
            for source in range(self.team_size):
                if source == self.identifier:
                    continue
                observed = self._observed_tiles.get((source, (row, col)))
                if observed is not None:
                    peer |= observed
            total = self._coverage_all[nr:nr + nh, nc:nc + nw]
            total[:] = peer
            own = self._observed_tiles.get((self.identifier, (row, col)))
            if own is not None:
                total |= own
        self._coverage_dirty.clear()

    def coverage(self, local_mapper=None):
        if self._source_transforms:
            from .slam_navigation import warp_grid
            total = np.zeros_like(self._coverage_all)
            sources = {source for source, _ in self._tiles}
            for source in sources:
                _, _, observed = self._source_arrays(source, local_mapper)
                if source in self._source_transforms:
                    observed = warp_grid(observed, self._source_transforms[source], self.size,
                                         self.resolution, y_down=True)
                total |= observed
            if local_mapper is not None:
                total |= local_mapper.observed
            return float(total.mean())
        self._refresh_coverage()
        if local_mapper is None:
            return float(self._coverage_all.mean())
        latest = np.asarray(local_mapper.observed)
        if latest.shape != self._coverage_peers.shape:
            raise ValueError("Local observed map shape disagrees with map")
        # The live local observation always supersedes its published tiles.
        return float(np.logical_or(self._coverage_peers, latest).mean())

    def navigation_grid(self):
        """Return conservative shared navigation evidence.
        This exposes only peer-published tiles and never bypasses local safety checks."""
        if not hasattr(self, "_nav_grid"):
            return None
        return self._nav_grid

    def summary(self):
        sources = [source for source, count in enumerate(self._source_counts) if count]
        return {"sources": tuple(sources), "source_tiles": len(self._tiles),
                "bytes": self._cache_bytes,
                "cachebytes": self._cache_bytes,
                "local_tiles": self._source_counts[self.identifier],
                "sent_tiles": self.sent_tiles, "received_tiles": self.received_tiles,
                "received_bytes": self.received_bytes,
                "rejected": self.rejected,
                "source_status": self.source_status(),
                "max_source_tiles": self.team_size * self.tile_rows * self.tile_cols}
