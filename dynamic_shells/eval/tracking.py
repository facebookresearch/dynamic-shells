# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tracking with the mesh as the model: a pixel's track is the surface point it sees at its frame (its z-buffered face
and barycentrics), on that face at every target frame (one connectivity: the same face, exactly).

- Kubric: movif-bench's protocol on its 3D ground-truth tracks (`som_wrapper.movif.predict_tracks` renders the
  queries, `MovifGT.score`): 3D EPE and delta < 5 / 10 cm over every (query, other frame) pair, the 2D average PCK.
- iPhone: Shape of Motion's keypoint protocol, its Validator and its evaluate_iphone.py, unchanged, in its own
  normalised world (the data's cached scene normalisation, the same for every method; the script pads the keypoints a
  model does not predict with the world origin): 3D EPE, PCK, 2D AJ, average PCK, occlusion accuracy.
Both are Shape of Motion's code, reached through the upstream registry.
"""

from __future__ import annotations

import torch

from dynamic_shells.eval.photometric import fit_near, rasterize


class TrackModel:
    """The render contract SoM's Validator and `movif.predict_tracks` read, with the posed mesh (`DatasetMesh`) as the
    model. `norm` = (transfm (4, 4), scale): the mesh moved into a normalised world, x_n = (transfm x) / scale."""

    def __init__(self, mesh, w2cs=None, norm=None, near: float | None = None):
        self.mesh, self.training, self.w2cs, self.has_bg = mesh, False, w2cs, False
        self.near = fit_near("") if near is None else near
        self.norm = None if norm is None else (norm[0].to(mesh.device).float(), float(norm[1]))

    def _n(self, v):
        if self.norm is None:
            return v
        T, sc = self.norm
        return (v @ T[:3, :3].T + T[:3, 3]) / sc

    @torch.no_grad()
    def render(self, t, w2cs, Ks, img_wh, target_ts=None, target_w2cs=None, **_):
        dev = self.mesh.device
        W, H = int(img_wh[0]), int(img_wh[1])
        faces = self.mesh.faces
        r = rasterize(self._n(self.mesh.verts(int(t))), faces, w2cs[0].float(), Ks[0].float(), (W, H), self.near,
                      need_normal=True)
        img = r["normal"][..., 2:].abs().expand(-1, -1, 3)
        out = {"img": img[None], "depth": r["depth"][None, ..., None]}
        if target_ts is None:
            return out
        cov, fid, b = r["coverage"], r["fid"], r["bary"]
        tracks = torch.zeros(H, W, len(target_ts), 3, device=dev)
        if bool(cov.any()):
            f = faces[fid[cov]]
            w = torch.stack([b[cov][:, 0], b[cov][:, 1], 1 - b[cov][:, 0] - b[cov][:, 1]], -1)  # nvdiffrast (u, v)
            for k, (s, wc) in enumerate(zip([int(x) for x in target_ts], target_w2cs)):
                X = (self._n(self.mesh.verts(s))[f] * w[..., None]).sum(1)
                wc = wc.float()
                tk = tracks[:, :, k]
                tk[cov] = X @ wc[:3, :3].T + wc[:3, 3]
        out["tracks_3d"] = tracks[None]
        return out


def movif(mesh, G, wrapper) -> dict:
    """movif-bench's scores of the mesh's tracks of the ground truth `G`'s queries (`protocol.movif_gt`)."""
    w2cs = torch.stack([c.w2c for c in G.cams]).to(mesh.device)
    model = TrackModel(mesh, w2cs, near=fit_near("movif"))
    return G.score(wrapper("som").movif_tracks(G, model))


def iphone(S, mesh, wrapper) -> dict:
    """Shape of Motion's iPhone keypoint scores of the mesh (the scene `S`'s data)."""
    return wrapper("som").iphone_keypoints(S.root, lambda T, sc: TrackModel(mesh, norm=(T, sc), near=fit_near("iphone")),
                                           S.train[0].w2c_np, mesh.device)
