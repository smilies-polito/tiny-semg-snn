"""The network of the paper: encoder (resonator bands -> two-stage leaky cascade -> send-on-delta events) -> one
layer of LIF neurons -> a leaky readout.

    input   x       [batch, time, channel]   z-scored signal, one row per 1 ms step
    output  logits  [batch, time, class]     the readout membrane at every step

Time constants are in ms; at 1 kHz one step is 1 ms, so a decay per step is ``exp(-1 / tau_ms)``.
Encoder inputs: (dendrites on) the channels followed by the differences of neighbouring electrodes around each ring,
then (broadband on) each channel rectified, then each channel's band envelopes, channel-major. Every input drives a
cascade of K stages (one per ``taus_ms``); the stages are the encoder's traces, input-major [I * K].
"""
import math

import torch
from torch import nn

SURROGATE_SLOPE = 25.0  # sharpness of the smooth stand-in for the spike in the backward pass (fast sigmoid)
ENC_GAIN_INIT = 0.3  # starting gain of every encoder stage
MAX_BAND_HZ = 490.0  # learned band frequencies stay below the Nyquist frequency (500 Hz at 1 kHz)
THRESHOLD = 1.0  # of every LIF neuron


class Net(nn.Module):
    def __init__(self, n_in: int, n_classes: int, rings: list[list[int]], dendrites: bool, broadband: bool,
                 bands_hz: list[float], band_tau_ms: float, taus_ms: list[float], hidden: int, mem_decay: float,
                 readout_decay: float, delta_rel: float):
        """n_in: electrodes C; rings: electrode indices in order around the arm, one list per ring; dendrites: add the
        neighbour differences of every ring as extra channels; broadband: each rectified channel is an encoder input
        next to its bands; bands_hz, band_tau_ms: resonator centres and their starting damping; taus_ms: one cascade
        stage per tau; hidden: LIF neurons; mem_decay: their fixed decay per step; readout_decay: the readout
        membrane's starting decay; delta_rel: send-on-delta event size in units of each stage's spread (0 = off)."""
        super().__init__()
        self.n_in, self.broadband, self.delta_rel = n_in, broadband, float(delta_rel)
        freq = torch.log(torch.tensor([float(f) for f in bands_hz]))
        self.log_band_freq = nn.Parameter(freq)
        self.log_band_tau = nn.Parameter(torch.full_like(freq, math.log(band_tau_ms)))
        self.register_buffer("dendrite", ring_differences(rings, n_in) if dendrites else None)  # [C, C] or None
        self.n_channels = 2 * n_in if dendrites else n_in  # channels into |.| and the bands
        n_inputs = self.n_channels * (int(broadband) + len(bands_hz))
        k = len(taus_ms)
        # One tau per stage [I, K], fixed at taus_ms (a buffer, not trained); log(tau) as the checkpoints store it
        self.register_buffer("log_tau", torch.log(torch.tensor([float(t) for t in taus_ms])).repeat(n_inputs, 1))
        self.gain = nn.Parameter(torch.full((n_inputs, k), ENC_GAIN_INIT))
        self.bias = nn.Parameter(torch.zeros(n_inputs, k))
        self.fc = nn.Linear(n_inputs * k, hidden)
        self.mem_decay = mem_decay
        self.readout = Readout(hidden, n_classes, readout_decay)
        self.register_buffer("delta_step", None, persistent=False)  # event size per stage; None = values every step
        self.events = None  # with send-on-delta on: events sent at each step of the last forward [batch, time]
        self.rate = 0.0  # mean spike of the hidden layer at the last forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, time, channel] -> logits [batch, time, class]."""
        return self.readout(self.spikes(self.heard(x)))

    def heard(self, x: torch.Tensor) -> torch.Tensor:
        """What the hidden layer receives [batch, time, I*K] for the signal x (``received``)."""
        return self.received(self.encode(x))

    def received(self, m: torch.Tensor) -> torch.Tensor:
        """What the hidden layer receives of the encoder's output m [batch, time, I*K]: m rebuilt from its events when
        send-on-delta is on, else m itself. Sets ``events``."""
        if self.delta_step is None:
            return m
        m, events = send_on_delta(m, self.delta_step)
        self.events = events.detach()
        return m

    def spikes(self, heard: torch.Tensor) -> torch.Tensor:
        """The LIF layer's spikes [batch, time, hidden] for its input ``heard``."""
        s = lif(self.fc(heard), self.mem_decay, THRESHOLD)
        self.rate = float(s.detach().mean())
        return s

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The encoder's output m = gain * stage + bias [batch, time, I*K]."""
        return self.stages(x) * self.gain.flatten() + self.bias.flatten()

    def stages(self, x: torch.Tensor) -> torch.Tensor:
        """The cascade stages of every input [batch, time, I*K], all >= 0."""
        return cascade_integrate(self.inputs(x), torch.exp(-1.0 / self.log_tau.exp())).flatten(2)

    def inputs(self, x: torch.Tensor) -> torch.Tensor:
        """The encoder's inputs [batch, time, I], all >= 0 (module docstring)."""
        if self.dendrite is not None:
            x = torch.cat([x, x @ self.dendrite.T], dim=-1)  # [batch, time, 2C]: electrodes, then the differences
        envelopes = resonator_envelopes(x, self.log_band_freq.exp(), self.log_band_tau.exp())  # [batch, time, C*B]
        return torch.cat([x.abs(), envelopes], dim=-1) if self.broadband else envelopes

    def set_delta(self, step: torch.Tensor | None):
        """Send the encoder's stages as events of size ``step`` [I*K] (> 0), or as values again (None)."""
        self.delta_step = step  # a registered buffer, so .to(device) moves it with the net

    def clamp_(self):
        """Keep the learned bands below the Nyquist frequency, damping at least one step."""
        with torch.no_grad():
            self.log_band_freq.clamp_(math.log(1.0), math.log(MAX_BAND_HZ))
            self.log_band_tau.clamp_(min=0.0)  # log(1 ms)


class Readout(nn.Module):
    """Linear from the spikes to one current per class, then a leaky membrane per class (never spikes).

    Each class has its own trained time constant, starting at ``decay``. The current is scaled by (1 - d) / (1 - d0)
    (d the decay now, d0 at the start), so a longer tau widens the window without making the membrane louder.
    """

    def __init__(self, n_in: int, n_classes: int, decay: float):
        super().__init__()
        self.fc = nn.Linear(n_in, n_classes)
        self.decay = decay
        self.log_tau = nn.Parameter(torch.full((n_classes,), math.log(-1.0 / math.log(decay))))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """s: [batch, time, n_in] -> membrane [batch, time, class]."""
        d = torch.exp(-1.0 / self.log_tau.exp())  # [class]
        return leaky_integrate(self.fc(s) * (1 - d) / (1 - self.decay), d)


def ring_differences(rings: list[list[int]], n_in: int) -> torch.Tensor:
    """The bipolar dendrites [C, C]: row r = (e_i - e_j) / sqrt 2 for the r-th pair (i, j) of neighbouring
    electrodes, going round each ring in order (closing it). The rings must cover the C electrodes."""
    pairs = [(ring[i], ring[(i + 1) % len(ring)]) for ring in rings for i in range(len(ring))]
    if len(pairs) != n_in:
        raise ValueError(f"dataset.rings give {len(pairs)} neighbour pairs, the dendrites need one per electrode ({n_in})")
    m = torch.zeros(n_in, n_in)
    for row, (i, j) in enumerate(pairs):
        m[row, i], m[row, j] = 1 / math.sqrt(2), -1 / math.sqrt(2)
    return m


class FastSigmoidSpike(torch.autograd.Function):
    """A spike: 1 where the input is above 0, else 0. The backward pass uses the slope of a fast sigmoid,
    1 / (1 + 25 |x|)^2, because the real step has gradient 0 almost everywhere."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, slope: float = SURROGATE_SLOPE) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        return grad_out / (1 + ctx.slope * x.abs()) ** 2, None


def cascade_integrate(r: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    """A chain of K leaky averages per input: ``s_1[t] = d_1 s_1[t-1] + (1 - d_1) r[t]`` and
    ``s_k[t] = d_k s_k[t-1] + (1 - d_k) s_{k-1}[t-1]``: each stage reads the one before it one step late.
    r: [batch, time, I]; decay: [I, K]. Returns [batch, time, I, K], from 0.
    """
    mem = r.new_zeros(r.shape[0], *decay.shape)  # [batch, I, K]
    out = []
    for t in range(r.shape[1]):
        mem = decay * mem + (1 - decay) * torch.cat([r[:, t, :, None], mem[..., :-1]], dim=-1)
        out.append(mem)
    return torch.stack(out, dim=1)


def leaky_integrate(current: torch.Tensor, decay) -> torch.Tensor:
    """A non-spiking leaky membrane: ``mem[t] = decay * mem[t-1] + current[t]``, from 0.
    current: [batch, time, neuron]; decay: a float or a tensor [neuron]. Returns [batch, time, neuron].
    """
    mem = torch.zeros_like(current[:, 0])
    out = []
    for t in range(current.shape[1]):
        mem = decay * mem + current[:, t]
        out.append(mem)
    return torch.stack(out, dim=1)


def lif(current: torch.Tensor, decay: float, theta: float) -> torch.Tensor:
    """LIF neurons over time: the membrane decays, adds the current, and spikes above ``theta``; a spike subtracts
    theta (not differentiated). current: [batch, time, neuron]. Returns spikes [batch, time, neuron], 0/1."""
    mem = torch.zeros_like(current[:, 0])
    out = []
    for t in range(current.shape[1]):
        mem = decay * mem + current[:, t]
        spike = FastSigmoidSpike.apply(mem - theta)
        mem = mem - spike.detach() * theta
        out.append(spike)
    return torch.stack(out, dim=1)


def send_on_delta(h: torch.Tensor, step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Send-on-delta coding: each trace sends a signed event when it has moved one ``step`` away from
    what the receiver last heard, and the receiver holds the sum of the events so far (a staircase).

    h: traces [batch, time, N]; step: event size per trace [N], > 0. Returns (staircase [batch, time, N], events
    [batch, time], the events sent at each step over all N traces). The rounding has no gradient, so the gradient
    passes straight through as if the staircase were h.
    """
    held, events = [], []
    with torch.no_grad():
        recon = torch.zeros_like(h[:, 0])  # [batch, N], what the receiver holds
        for t in range(h.shape[1]):
            k = torch.trunc((h[:, t] - recon) / step)  # whole steps moved since the last event, signed
            recon = recon + k * step
            held.append(recon)
            events.append(k.abs().sum(-1))
    stair = torch.stack(held, dim=1)
    return h + (stair - h).detach(), torch.stack(events, dim=1)


def resonator_envelopes(x: torch.Tensor, freq_hz: torch.Tensor, tau_ms: torch.Tensor) -> torch.Tensor:
    """Band envelopes of every channel from linear resonators (the sub-threshold part of a resonate-and-fire
    neuron). x: [batch, time, C]; freq_hz, tau_ms: [B]. Returns [batch, time, C*B] (channel-major), all >= 0.

    Each (channel, band) holds a complex state z, rotated by omega = 2 pi f dt and shrunk by r = exp(-dt / tau) per
    step: z[t] = r e^{i omega} z[t-1] + x[t]. |z| is the band's envelope; the (1 - r) factor makes it an average.
    """
    omega = 2 * math.pi * freq_hz / 1000  # [B] rotation per step
    r = torch.exp(-1.0 / tau_ms)  # [B]
    rc, rs = r * torch.cos(omega), r * torch.sin(omega)  # r e^{i omega} as real and imaginary parts
    drive = x[..., None]  # [batch, time, C, 1]: every channel drives all B bands
    a = torch.zeros(x.shape[0], x.shape[2], len(r), device=x.device, dtype=x.dtype)  # Re z [batch, C, B]
    b = torch.zeros_like(a)  # Im z
    out = []
    for t in range(x.shape[1]):
        a, b = rc * a - rs * b + drive[:, t], rs * a + rc * b
        out.append(torch.sqrt(a * a + b * b + 1e-8))  # the 1e-8 keeps the gradient finite at z = 0
    return ((1 - r) * torch.stack(out, dim=1)).flatten(2)
