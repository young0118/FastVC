"""Convert TPS control-point displacements to a dense sampling flow."""

import torch


def _meshgrid(source, height, width):
    # The original CPU axes have different rounding from CUDA linspace.
    y_axis = torch.linspace(-1.0, 1.0, height, device="cpu").to(source.device)
    x_axis = torch.linspace(-1.0, 1.0, width, device="cpu").to(source.device)
    y, x = torch.meshgrid(y_axis, x_axis, indexing="ij")
    x = x.reshape(1, 1, -1)
    y = y.reshape(1, 1, -1)

    d2 = torch.square(x - source[:, :, 0].unsqueeze(2)) + torch.square(y - source[:, :, 1].unsqueeze(2))
    radial = d2 * torch.log(d2 + 1e-9)
    batch = source.shape[0]
    x = x.expand(batch, -1, -1)
    y = y.expand(batch, -1, -1)
    return torch.cat((torch.ones_like(x), x, y, radial), dim=1)


def _solve_system(source, target):
    batch, num_points, _ = source.shape
    points = torch.cat((source.new_ones((batch, num_points, 1)), source), dim=2)
    d2 = torch.sum(torch.square(points.unsqueeze(2) - points.unsqueeze(1)), dim=3)
    radial = d2 * torch.log(d2 + 1e-9)
    top = torch.cat((points, radial), dim=2)
    bottom = torch.cat((source.new_zeros((batch, 3, 3)), points.transpose(1, 2)), dim=2)
    system = torch.cat((top, bottom), dim=1)
    padded_target = torch.cat((target, target.new_zeros((batch, 3, 2))), dim=1)
    coefficients = torch.matmul(torch.inverse(system.double()), padded_target.double())
    return coefficients.transpose(1, 2).float()


def transformer(source, target, out_size):
    """Return a B x 2 x H x W flow from normalized source and target points."""
    height, width = out_size
    coefficients = _solve_system(source, target)
    grid = _meshgrid(source, height, width)
    mapped = torch.matmul(coefficients, grid)
    flow_x = (mapped[:, 0, :] - grid[:, 1, :]) * (width / 2)
    flow_y = (mapped[:, 1, :] - grid[:, 2, :]) * (height / 2)
    return torch.stack((flow_x, flow_y), dim=1).reshape(source.shape[0], 2, height, width)
