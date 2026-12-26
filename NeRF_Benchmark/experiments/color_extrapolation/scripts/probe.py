"""Intervene on color only. World up is +Z for Blender and -Z for captures."""
import math
import torch as t
from torch.nn import functional as F


def elevation(d, up):
    return t.atan2(up * d[..., 2], d[..., :2].norm(dim=-1))


def rotate(d, angle, up):
    az = t.atan2(d[..., 1], d[..., 0])
    angle = t.as_tensor(angle, device=d.device, dtype=d.dtype).expand_as(az)
    return t.stack((az.cos()*angle.cos(), az.sin()*angle.cos(), up*angle.sin()), -1)


def color(net, features, direction):
    h = F.relu(net.lin0(t.cat((features, net.dir_enc(direction)), -1)))
    for layer in net.hidden:
        h = F.relu(layer(h))
    return net.head_color(h).sigmoid()


def checked(ref, value, name, errors, tol=2e-6):
    error = (ref - value).abs().max().item()
    if not math.isfinite(error) or error > tol:
        raise RuntimeError(f"{name} mismatch {error} > {tol}")
    errors[name] = max(errors.get(name, 0.), error)


def moments(w, distances):
    acc = w.sum(-1)
    depth = (w*distances).sum(-1)
    z = depth/acc.clamp_min(1e-8)
    variance = (w*(distances-z[:, None]).square()).sum(-1)/acc.clamp_min(1e-8)
    return dict(opacity=acc, depth=depth, normalized=z, variance=variance)


def support(x, d, centers, k):
    # Exact top-k angular neighbors among camera centers. No visibility claim.
    best = x.new_empty(len(x), 0)
    ids = t.empty_like(best, dtype=t.long)
    for start in range(0, len(centers), 16):
        rays = F.normalize(x[:, None] - centers[None, start:start+16], dim=-1)
        sim = (rays*d[:, None]).sum(-1)
        indices = t.arange(start, start+sim.shape[1], device=x.device).expand_as(sim)
        joined = t.cat((best, sim), 1)
        best, order = joined.topk(min(k, joined.shape[1]), dim=1)
        ids = t.cat((ids, indices), 1).gather(1, order)
    return ids, best[:, 0].clamp(-1, 1).acos()


def confidence(delta, tau):
    return (-0.5*(delta/math.radians(tau)).square()).exp()


def isolate(field, rays, centers, angles, up, ks, taus, errors, timings):
    from common.volume import sample_pdf, sample_stratified
    from run import sync
    net = field.models[0]
    origin, ray, near, far = rays
    captured = []

    def capture(module, args, result):
        captured.append((*args, *result))

    hook = net.register_forward_hook(capture)
    start = sync()
    try:
        base = field.call(*rays, False)
    finally:
        hook.remove()
    timings['baseline'] = timings.get('baseline', 0.) + sync()-start
    x, d, rgb, sigma = captured[-1]
    coarse = sample_stratified(near, far, 32, False)
    mid = (coarse[:, 1:]+coarse[:, :-1])/2
    extra = sample_pdf(mid, base['weights_coarse'][:, :-1], 16, det=True)
    distances = t.cat((coarse, extra), 1).sort(1).values
    expected = origin[:, None] + ray[:, None]*distances[..., None]
    checked(expected.reshape(-1, 3), x, 'positions', errors)
    checked(F.normalize(ray, dim=-1)[:, None].expand_as(expected).reshape(-1,3),
            d, 'physical_direction', errors)
    weights = base['weights']
    dt = t.diff(distances, append=distances[:, -1:])
    alpha = 1 - (-sigma.reshape_as(dt)*dt).exp()
    trans = t.cumprod(t.cat((t.ones_like(alpha[:, :1]), 1-alpha+1e-10), 1), 1)[:, :-1]
    checked(alpha*trans, weights, 'integrator_weights', errors)
    maps = moments(weights, distances)
    checked(maps['opacity'], base['acc'].flatten(), 'opacity', errors)
    checked(maps['depth'], base['depth'], 'depth', errors)
    fixed = dict(x=x, sigma=sigma, weights=weights, distances=distances,
                 alpha=alpha, transmittance=trans, ray=ray, origin=origin, **maps)
    snapshot = {k:v.clone() for k,v in fixed.items()}
    feat = net.features(x)
    checked(rgb, color(net, feat, d), 'color_head', errors)
    def integrate(c):
        return (weights[..., None]*c.reshape(*weights.shape, 3)).sum(1) + (1-base['acc'])
    checked(base['rgb'], integrate(rgb), 'baseline_rgb', errors)
    outputs = {'baseline':base['rgb'], 'gray':1-0.5*base['acc'].expand(-1,3)}
    def measure(name, fn):
        start = sync()
        result = fn()
        timings[name] = timings.get(name, 0.) + sync()-start
        return result

    theta = elevation(d, up)
    projected = measure('project', lambda: color(net, feat, rotate(d, angles.median(), up)))
    outputs['project'] = integrate(projected)
    clamped = theta.clamp(angles.min(), angles.max())
    outputs['clamp'] = integrate(measure('clamp', lambda: color(net, feat, rotate(d, clamped, up))))
    ids, delta = measure('neighbors', lambda: support(x, d, centers, max(ks)))
    total = t.zeros_like(rgb)
    for j in range(max(ks)):
        total += measure('neighbor_rgb', lambda: color(net, feat, F.normalize(x-centers[ids[:,j]],dim=-1)))
        if j+1 in ks:
            outputs[f'avg{j+1}'] = integrate(total/(j+1))
    nearest = color(net, feat, F.normalize(x-centers[ids[:,0]], dim=-1))
    for label, gap, ref in [('range', (theta-clamped).abs(), projected),
                            ('point', delta, nearest)]:
        for tau in taus:
            name = f'{label}{tau}'
            outputs[name] = measure(name, lambda: integrate(t.lerp(ref, rgb, confidence(gap,tau)[:,None])))
    # A high-weight location per ray for direction sweeps. Exclude empty rays later.
    idx = weights.argmax(1)
    pick = t.arange(len(idx), device=x.device)*weights.shape[1]+idx
    maps['peak'] = weights.max(1).values
    maps['surface'] = x[pick]
    maps['nearest_angle_deg'] = delta[pick].rad2deg()
    for key, value in fixed.items():
        checked(snapshot[key], value, 'shared_'+key, errors, 0.)
    return outputs, maps


def angular_penalty(net, x, d, rgb, weights, up, sign):
    # d points into scene. Increasing camera elevation decreases ray elevation.
    theta = (elevation(d, up)-sign*math.radians(15)).clamp(-math.pi/2, math.pi/2)
    other = color(net, net.features(x).detach(), rotate(d, theta, up))
    weight = weights.detach().reshape(-1)
    return (weight*(other-rgb.detach()).square().mean(-1)).sum()/weight.sum().clamp_min(1e-8)
