"""Verify CUDA placement on the archived standalone MadNIS 1.0.0 path."""

from importlib.metadata import version

import torch
from madnis.integrator import Integrator
from madnis.integrator.losses import variance

from benchmark_analytic_drell_yan import BornTarget


def main():
    madnis_version = version("madnis")
    if madnis_version != "1.0.0":
        raise RuntimeError(f"Expected MadNIS 1.0.0, got {madnis_version}")

    device = torch.device("cuda:0")
    target = BornTarget(device)
    training_devices = []

    def integrand(points):
        training_devices.append(str(points.device))
        return target.smooth(points)

    integrator = Integrator(
        integrand,
        dims=2,
        loss=variance,
        batch_size=512,
        batch_size_threshold=-1,
        drop_zero_integrands=False,
        device=device,
        dtype=torch.float64,
    )
    integrator.train(1)
    flow = integrator.flow.eval()
    with torch.no_grad():
        samples = flow.sample(32, device=device, dtype=torch.float64)
        log_probabilities = flow.log_prob(samples)
    torch.cuda.synchronize(device)

    parameter_devices = {param.device for param in flow.parameters()}
    assert training_devices and set(training_devices) == {str(device)}
    assert parameter_devices == {device}
    assert samples.device == log_probabilities.device == device
    print(madnis_version, torch.__version__, torch.cuda.get_device_name(device))
    print(
        "training inputs", training_devices,
        "model", device,
        "samples", samples.device,
        "log_prob", log_probabilities.device,
    )


if __name__ == "__main__":
    main()
