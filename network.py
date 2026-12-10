"""Network for three-frame FastVC inference."""

import torch
import torch.nn as nn
from torchvision import models

from NST import NST
from DA_tps import generate_nonuniform_control_points
import tps_flow


def get_norm_mesh(mesh, height, width):
    batch_size = mesh.size()[0]
    mesh_w = mesh[...,0]*2./float(width) - 1.
    mesh_h = mesh[...,1]*2./float(height) - 1.
    norm_mesh = torch.stack([mesh_w, mesh_h], 2) # bs*N*2

    return norm_mesh.reshape([batch_size, -1, 2])


class CoupledTPS_PortraitNet(nn.Module):

    def __init__(self, control_point_device=None, *, nta_depth=1):
        super(CoupledTPS_PortraitNet, self).__init__()


        # suppose the input to be 32*24
        # the output resolution fould be 4*3
        self.regressNet_part1 = nn.Sequential(

            # input:  h/16 * w/16
            # 32*24
            nn.Conv2d(112, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # 16*12

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # 8*6

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
            # 4*3
        )

        self.regressNet_part2 = nn.Sequential(

            # input resolution: 4*3*128
            nn.Linear(in_features=1536, out_features=1024, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(in_features=1024, out_features=512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(in_features=512, out_features=172*2, bias=True)
        )


        # kaiming initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        self.feature_extractor = models.efficientnet_b0(weights=None).features[:6]
        self.vivit = NST(nta_depth=nta_depth)
        self.register_buffer(
            "_rigid_mesh_base",
            generate_nonuniform_control_points(batch_size=1, device=control_point_device),
            persistent=False,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Earlier checkpoints stored three unused fusion branches.
        retired = (prefix + "transformer.", prefix + "fam.", prefix + "sparse.")
        for key in tuple(state_dict):
            if key.startswith(retired):
                del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, input_tensor):
        """Predict one correction flow and its normalized TPS mesh."""
        batch_size, num_frames, _, height, width = input_tensor.shape
        rigid_mesh = self._rigid_mesh_base.expand(batch_size, -1, -1)
        norm_rigid_mesh = get_norm_mesh(rigid_mesh, height, width)

        frames = input_tensor.reshape(batch_size * num_frames, 3, height, width)
        feature = self.feature_extractor(frames)
        feature = feature.reshape(batch_size, num_frames, *feature.shape[1:])
        feature = self.vivit(feature)

        regression = self.regressNet_part1(feature).flatten(1)
        mesh_motion = self.regressNet_part2(regression).reshape(batch_size, 172, 2)
        pre_mesh = rigid_mesh + mesh_motion
        clamped_mesh = torch.stack(
            [pre_mesh[..., 0].clamp(0, width), pre_mesh[..., 1].clamp(0, height)],
            dim=-1,
        )
        norm_pre_mesh = get_norm_mesh(clamped_mesh, height, width)
        flow = tps_flow.transformer(norm_rigid_mesh, norm_pre_mesh, (height, width))
        return flow, norm_pre_mesh
