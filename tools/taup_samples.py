"""Generate layered-medium labels on CPU ObsPy or the SeismicX CUDA TauP solver."""
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np

PHASES = ("P", "S", "Pg", "Sg", "Pn", "Sn")
RAYS = ("p", "P", "Pg", "Pn", "s", "S", "Sg", "Sn")
COLUMNS = {"p": (0, 2), "P": (0,), "Pg": (0, 2), "Pn": (0, 4),
           "s": (1, 3), "S": (1,), "Sg": (1, 3), "Sn": (1, 5)}


def create_model(name, backend, device):
    if backend == "seismicx-cuda":
        from seismicx_cuda_taup import TauPyModel
        return TauPyModel(name, device=device)
    from obspy.taup import TauPyModel
    return TauPyModel(name, cache=False)


def surface_velocity(model):
    profile = model.model.s_mod.v_mod
    return [profile.evaluate_below(0, letter).item() for letter in ("p", "s")]


def init_cpu(name):
    global cpu_model
    cpu_model = create_model(name, "obspy", "cpu")


def empty_result(distances):
    result = np.zeros((len(distances), len(PHASES), 2), dtype=np.float32)
    result[..., 0] = np.inf
    return result


def update(result, distance_index, phase, time, angle, velocity):
    v = velocity[0 if phase[0].lower() == "p" else 1]
    vertical_slowness = math.cos(math.radians(angle)) / v if v > 0 else 0
    for column in COLUMNS[phase]:
        if time < result[distance_index, column, 0]:
            result[distance_index, column] = time, vertical_slowness


def run_cpu(task):
    from obspy.taup.seismic_phase import SeismicPhase

    depth, distances, receiver_depth = task
    radians_to_degrees = 180.0 / math.pi / cpu_model.model.radius_of_planet
    layer = cpu_model.model.depth_correct(float(depth)).split_branch(float(receiver_depth))
    phases = [SeismicPhase(name, layer, receiver_depth=float(receiver_depth)) for name in RAYS]
    result = empty_result(distances)
    velocity = surface_velocity(cpu_model)
    for j, distance in enumerate(distances * radians_to_degrees):
        for phase in phases:
            for arrival in phase.calc_time(float(distance), 0.1):
                update(result, j, phase.name, arrival.time, arrival.incident_angle, velocity)
    return result


def run_cuda(model, task, device, velocity):
    import torch

    depth, distances, receiver_depth = task
    degrees = torch.as_tensor(distances, device=device, dtype=torch.float64)
    degrees = degrees * (180.0 / math.pi / model.model.radius_of_planet)
    rays = model.get_travel_times_batch(float(depth), degrees, list(RAYS),
                                       receiver_depth_in_km=float(receiver_depth))
    result = empty_result(distances)
    for query, index, time, angle in zip(rays.query_index.cpu().tolist(),
                                         rays.phase_index.cpu().tolist(),
                                         rays.time.cpu().tolist(),
                                         rays.incident_angle.cpu().tolist()):
        update(result, query, rays.phase_names[index], time, angle, velocity)
    return result


def sample(name, backend, device, tasks, workers):
    if backend == "obspy":
        with ProcessPoolExecutor(max_workers=workers, initializer=init_cpu, initargs=(name,)) as pool:
            return np.stack(list(pool.map(run_cpu, tasks)))
    model = create_model(name, backend, device)
    velocity = surface_velocity(model)
    return np.stack([run_cuda(model, task, device, velocity) for task in tasks])
