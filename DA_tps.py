"""Generate the 172 control points used by FastVC."""

import torch


def remove_close_points(points, min_dist, width=512, height=384, margin=1e-3):
    """Filter close control points while keeping the boundary points."""
    keep = []

    # Test whether a point lies on any image boundary.
    def is_boundary_point(p):
        x, y = p[0], p[1]

        return (torch.abs(x) < margin or
                torch.abs(x - width) < margin or
                torch.abs(y) < margin or
                torch.abs(y - height) < margin)

    for p in points:
        # Keep all boundary points.
        if is_boundary_point(p):
            keep.append(p)
            continue

        # Always keep the first candidate.
        if len(keep) == 0:
            keep.append(p)
            continue

        # Require a minimum distance to every retained point.
        d = torch.norm(torch.stack(keep) - p, dim=1)
        if torch.min(d) > min_dist:
            keep.append(p)

    return torch.stack(keep) if keep else torch.empty((0, 2), device=points.device)


def generate_nonuniform_control_points(
    batch_size=1,
    width=512,
    height=384,
    grid_w=16,
    grid_h=12,
    density_factor=1.0,
    center_radius=75,
    boundary_margin=20,
    min_dist=15,
    num_boundary=15,
    device=None,
):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------
    # Build a uniform normalized grid.
    # ------------------------------------------------

    u = torch.linspace(-1, 1, grid_w + 1, device=device)
    v = torch.linspace(-1, 1, grid_h + 1, device=device)

    uu, vv = torch.meshgrid(u, v, indexing="ij")

    # ------------------------------------------------
    # Convert to polar coordinates.
    # ------------------------------------------------

    r = torch.sqrt(uu ** 2 + vv ** 2)
    r_norm = r / torch.sqrt(torch.tensor(2.0, device=device))

    # ------------------------------------------------
    # Redistribute the points with a nonuniform radial map.
    # ------------------------------------------------

    eps = 1e-6

    numerator = torch.log(1 + density_factor * r_norm)
    denominator = torch.log(torch.tensor(1 + density_factor, device=device))

    r_mapped = numerator / denominator

    r_new = r_mapped * r / (r_norm + eps)

    theta = torch.atan2(vv, uu)

    u_new = r_new * torch.cos(theta)
    v_new = r_new * torch.sin(theta)

    # ------------------------------------------------
    # Map points back to image coordinates.
    # ------------------------------------------------

    x_coords = (u_new + 1) / 2 * width
    y_coords = (v_new + 1) / 2 * height

    grid = torch.stack([x_coords, y_coords], dim=-1)
    grid = grid.reshape(-1, 2)

    # ------------------------------------------------
    # Remove points from the center.
    # ------------------------------------------------

    center_x = width / 2
    center_y = height / 2

    dist = torch.sqrt(
        (grid[:, 0] - center_x) ** 2 +
        (grid[:, 1] - center_y) ** 2
    )

    mask = dist > center_radius
    sparse_center = grid[mask]

    # ------------------------------------------------
    # Remove points close to the boundary.
    # ------------------------------------------------

    mask2 = (
        (sparse_center[:, 0] > boundary_margin) &
        (sparse_center[:, 0] < width - boundary_margin) &
        (sparse_center[:, 1] > boundary_margin) &
        (sparse_center[:, 1] < height - boundary_margin)
    )

    sparse_center = sparse_center[mask2]

    # ------------------------------------------------
    # Add boundary points without duplicate corners.
    # ------------------------------------------------

    xs = torch.linspace(0, width, num_boundary, device=device)
    ys = torch.linspace(0, height, num_boundary, device=device)

    boundary_points = []

    for x in xs:
        boundary_points.append([x, 0])
        boundary_points.append([x, height])

    for y in ys[1:-1]:
        boundary_points.append([0, y])
        boundary_points.append([width, y])

    boundary_points = torch.tensor(boundary_points, device=device)

    # ------------------------------------------------
    # Combine interior and boundary points.
    # ------------------------------------------------

    grid = torch.cat([sparse_center, boundary_points], dim=0)

    # ------------------------------------------------
    # Filter out points that are too close together.
    # ------------------------------------------------

    grid = remove_close_points(grid, min_dist)

    # ------------------------------------------------
    # Expand the control-point grid across the batch.
    # ------------------------------------------------

    grid = grid.unsqueeze(0).expand(batch_size, -1, -1)

    return grid
