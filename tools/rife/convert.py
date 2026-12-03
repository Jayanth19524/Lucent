"""Convert RIFE 4.25 lite to Core ML: two half-res frames in -> motion (4ch) + blend mask (1ch) out.
The full-resolution warp/blend is done afterwards in Lucent's Metal shader."""
import sys, os, time
import numpy as np, torch, torch.nn.functional as F
import coremltools as ct

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R, "Practical-RIFE"))
sys.path.insert(0, os.path.join(R, "dl", "train_log"))
import model.warplayer as wl

W, H = int(sys.argv[1]), int(sys.argv[2])          # padded model input size (multiples of 128)
SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
GRID = torch.stack(torch.meshgrid(torch.linspace(-1.0, 1.0, W), torch.linspace(-1.0, 1.0, H), indexing="xy"), -1)[None]  # 1,H,W,2
FLOW_NORM = torch.tensor([2.0 / (W - 1.0), 2.0 / (H - 1.0)]).view(1, 1, 1, 2)

def warp(tenInput, tenFlow):
    """RIFE's backward warp with constant grid; edge clamping = padding_mode 'border'."""
    g = (GRID + tenFlow.permute(0, 2, 3, 1) * FLOW_NORM).clamp(-1, 1)
    return F.grid_sample(tenInput, g, mode="bilinear", padding_mode="zeros", align_corners=True)

wl.warp = warp
import IFNet_HDv3
IFNet_HDv3.warp = warp
from IFNet_HDv3 import IFNet, IFBlock

def ifblock_forward(self, x, flow=None, scale=1):
    """IFBlock.forward with explicit output sizes instead of scale_factor (needed for Core ML)."""
    h, w = H, W   # every IFBlock input is at model input resolution
    sh, sw = int(round(h / scale)), int(round(w / scale))
    x = F.interpolate(x, size=(sh, sw), mode="bilinear", align_corners=False)
    if flow is not None:
        flow = F.interpolate(flow, size=(sh, sw), mode="bilinear", align_corners=False) * (1. / scale)
        x = torch.cat((x, flow), 1)
    feat = self.conv0(x)
    feat = self.convblock(feat)
    tmp = self.lastconv(feat)
    tmp = F.interpolate(tmp, size=(h, w), mode="bilinear", align_corners=False)
    return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

IFBlock.forward = ifblock_forward

class FlowOnly(torch.nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, img0, img1):
        """IFNet.forward (RIFE 4.25, fast mode, t = 0.5) with constant shapes for Core ML."""
        n = self.net
        sl = [32 / SCALE, 16 / SCALE, 8 / SCALE, 4 / SCALE, 1 / SCALE]
        t = img0[:, :1] * 0 + 0.5
        f0, f1 = n.encode(img0), n.encode(img1)
        blocks = [n.block0, n.block1, n.block2, n.block3, n.block4]
        flow, mask, feat = blocks[0](torch.cat((img0, img1, f0, f1, t), 1), None, scale=sl[0])
        w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        for i in range(1, 5):
            wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
            fd, mask, feat = blocks[i](torch.cat((w0, w1, wf0, wf1, t, mask, feat), 1), flow, scale=sl[i])
            flow = flow + fd
            w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        return flow, torch.sigmoid(mask)

net = IFNet()
state = torch.load(os.path.join(R, "dl/train_log/flownet.pkl"), map_location="cpu", weights_only=True)
net.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=False)
model = FlowOnly(net).eval()

ex = (torch.rand(1, 3, H, W), torch.rand(1, 3, H, W))
with torch.no_grad():
    traced = torch.jit.trace(model, ex)
ml = ct.convert(traced,
                inputs=[ct.TensorType("img0", shape=(1, 3, H, W), dtype=np.float16), ct.TensorType("img1", shape=(1, 3, H, W), dtype=np.float16)],
                outputs=[ct.TensorType("flow", dtype=np.float16), ct.TensorType("mask", dtype=np.float16)],
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS14)
out = os.path.join(R, f"RIFE425lite_fp16_{W}x{H}.mlpackage")
ml.save(out)
print("saved", out)

