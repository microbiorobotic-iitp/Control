"""microctl - unified teleoperation layer for the magnetic microrobot coil system.

Pipeline (see docs/ARCHITECTURE.md):

    Xbox / keyboard / CLI  ->  Command (commands.py)  ->  CommandPipeline.validate
        ->  SafetySupervisor (safety.py)  ->  Setpoints + shaping (setpoints.py)
        ->  controller (controllers.py) with estimator (estimators.py)
        ->  CoilDriver (plant.py: Arduino, simulator or null)  ->  feedback (camera tracker / simulator)

Everything that talks to the coils goes through ControlRuntime (runtime.py); input sources never
write to hardware directly.
"""
__all__ = ['commands', 'setpoints', 'safety', 'plant', 'estimators', 'controllers', 'runtime', 'cli']
