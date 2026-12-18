"""Resolve the controller class provided by ``my_drone_eval.py``.

The controller module may expose either of the following entry points:

* a factory::

      def drone_class_for_mode(mode: str) -> type

* a class named ``MyDroneEval``

The factory takes precedence when both are present. See
``doc/02-无人机控制与接口.md`` for controller integration examples.

The resolver is part of the simulation launcher and lives outside the
controller implementation directory ``solutions/``.

This module stays import-light: ``launcher.py`` imports it at module scope,
before any simulation module loads.
"""

from typing import Any

ENTRY_MODULE = "my_drone_eval"
FACTORY_NAME = "drone_class_for_mode"
CLASS_NAME = "MyDroneEval"


def resolve_drone_class(module: Any, mode: str) -> type:
    """Return the drone class *module* provides for *mode*.

    *module* is the imported ``swarm_rescue.solutions.my_drone_eval`` module.
    Raises ``AttributeError`` when it defines neither entry point -- which the
    evaluator already refuses at install time, so reaching it means the
    installed entry module is not the submission's.
    """
    factory = getattr(module, FACTORY_NAME, None)
    if callable(factory):
        drone_class = factory(mode)
        if drone_class is None:
            raise TypeError(
                f"{ENTRY_MODULE}.{FACTORY_NAME}({mode!r}) returned None; it must "
                "return the drone class for that mode"
            )
        return drone_class

    drone_class = getattr(module, CLASS_NAME, None)
    if isinstance(drone_class, type):
        return drone_class

    raise AttributeError(
        f"{ENTRY_MODULE}.py defines neither {FACTORY_NAME}(mode) nor "
        f"class {CLASS_NAME}"
    )


def drone_class_for_mode(mode: str) -> type:
    """Resolve the class from the installed entry module.

    Convenience wrapper for callers that only have a mode string (the launcher
    and the organizer scripts). It imports lazily so importing this module never
    pulls in participant code.
    """
    from swarm_rescue.solutions import my_drone_eval as entry_module

    return resolve_drone_class(entry_module, mode)
