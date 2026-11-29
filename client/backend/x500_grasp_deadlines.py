"""Separate native computation wall budgets from physical simulation time."""

NATIVE_REQUEST_WALL_SEC = 900.0
# Total resource allocation: three sequential native requests plus 900 seconds
# for remaining work. Unused request time remains available inside this total
# cap; this is not a separate physical cap or a SIM-to-wall conversion.
PICKUP_WALL_SEC = 3 * NATIVE_REQUEST_WALL_SEC + 900.0
NATIVE_PHASES = frozenset(('grasp_placement', 'carry_selection', 'arm_planning', 'contact_approach_audit', 'support_departure_audit'))


def check_pickup_deadlines(phase, phase_sim_sec, phase_wall_sec, pickup_wall_sec):
    if phase in ('idle', 'carrying', 'failed'):
        return
    if pickup_wall_sec > PICKUP_WALL_SEC:
        raise TimeoutError('SO100 pickup exceeded total wall-clock budget')
    if phase in NATIVE_PHASES:
        if phase_wall_sec > NATIVE_REQUEST_WALL_SEC:
            raise TimeoutError('SO100 computation exceeded wall-clock budget: ' + phase)
    elif phase_sim_sec > 180:
        raise TimeoutError('SO100 physical phase timed out: ' + phase)
