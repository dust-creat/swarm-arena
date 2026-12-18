"""
Default controller selection for the simulation launcher.
"""

from swarm_rescue.simulation.reporting.team_mode import TeamMode
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample


def drone_class_for_mode(mode: str):
    """
    Return the concrete drone class for the given team mode.
    """
    team_mode = TeamMode.from_string(mode)
    if team_mode == TeamMode.PLACE:
        from swarm_rescue.solutions.red.drone import RedDrone

        return RedDrone
    return MyDroneRescueExample