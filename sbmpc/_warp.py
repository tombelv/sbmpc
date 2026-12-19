"""Bind a complete MuJoCo Warp trajectory and its state adjoint to JAX."""

from functools import cache

import jax
import mujoco as mj
import mujoco_warp as mjw
import warp as wp

Matrix = wp.array2d[wp.float32]
Tensor = wp.array3d[wp.float32]
Counter = wp.array[wp.int32]


@wp.kernel
def _load(
    states: Tensor,
    controls: Tensor,
    remaining: Counter,
    stride: int,
    reverse: bool,
    q: Matrix,
    v: Matrix,
    u: Matrix,
):
    i, j = wp.tid()
    step = remaining[0] - 1 if reverse else states.shape[0] - 1 - remaining[0]
    if j < q.shape[1]:
        q[i, j] = states[step, i, j]
    if j < v.shape[1]:
        v[i, j] = states[step, i, q.shape[1] + j]
    if j < u.shape[1]:
        u[i, j] = controls[i, step // stride, j]


@wp.kernel
def _store(q: Matrix, v: Matrix, remaining: Counter, states: Tensor):
    i, j = wp.tid()
    step = states.shape[0] - remaining[0]
    if j < q.shape[1]:
        states[step, i, j] = q[i, j]
    if j < v.shape[1]:
        states[step, i, q.shape[1] + j] = v[i, j]


@wp.kernel
def _add_cost_gradient(
    seeds: Tensor, remaining: Counter, stride: int, gq: Matrix, gv: Matrix
):
    i, j = wp.tid()
    # Only control boundaries have a cost, including the terminal state.
    if remaining[0] % stride == 0:
        t = remaining[0] // stride
        if j < gq.shape[1]:
            gq[i, j] += seeds[t, i, j]
        if j < gv.shape[1]:
            gv[i, j] += seeds[t, i, gq.shape[1] + j]


@wp.kernel
def _decrement(remaining: Counter):
    remaining[0] -= 1


def make_operators(model: mj.MjModel, n: int, substeps: int, feedback: bool):
    """Share the model and physics workspace across a controller's graph captures."""
    if model.na:
        raise ValueError("The rollout state needs actuator activation for this model")
    wp.init()
    device = wp.device_from_jax(jax.devices()[0])
    with wp.ScopedDevice(device):
        m = mjw.put_model(model)
        d, out = (mjw.make_data(model, nworld=n) for _ in range(2))
        bc = mjw.create_backward_context(m, d) if feedback else None

    nx = model.nq + model.nv
    dim = (n, max(model.nq, model.nv, model.nu))

    @cache
    def operators(horizon: int, gradients: bool):
        with wp.ScopedDevice(device):
            return capture_horizon(horizon, gradients)

    def capture_horizon(horizon, gradients):
        # Store intermediate physics states only when the adjoint will need them.
        stride = substeps if gradients else 1
        steps = horizon * stride
        xs = wp.empty((steps + 1, n, nx), dtype=float)
        us = wp.zeros((n, horizon, model.nu), dtype=float)
        remaining = wp.zeros(1, dtype=int)

        # Warm up both directions at the first state. All-zero qpos would
        # give free and ball joints invalid quaternions.
        remaining.fill_(steps + 1)
        wp.launch(_store, dim, [d.qpos, d.qvel, remaining, xs])

        def capture(body, warmup_count):
            remaining.fill_(warmup_count)
            body()
            with wp.ScopedCapture(device=device) as cap:
                # CUDA conditional nodes disallow scratch allocations in mjw.step.
                # On CPU a captured loop keeps graph size independent of the horizon.
                if device.is_cuda:
                    for _ in range(steps):
                        body()
                else:
                    wp.capture_while(remaining, body)
            return cap.graph

        def load(reverse):
            wp.launch(
                _load, dim, [xs, us, remaining, stride, reverse, d.qpos, d.qvel, d.ctrl]
            )

        def advance():
            load(False)
            for j in range(substeps // stride):
                if j:
                    wp.copy(d.qpos, out.qpos)
                    wp.copy(d.qvel, out.qvel)
                mjw.step(m, d, out, bc=bc)
            wp.launch(_store, dim, [out.qpos, out.qvel, remaining, xs])
            wp.launch(_decrement, 1, [remaining])

        graph = capture(advance, steps)

        def forward(initial: Matrix, controls: Tensor, states: Tensor):
            wp.copy(xs[0], initial)
            wp.copy(us, controls)
            remaining.fill_(steps)
            wp.capture_launch(graph)
            wp.copy(states, xs)

        def bind(fn, outputs):
            return wp.jax_callable(
                fn,
                num_outputs=len(outputs),
                output_dims=outputs,
                graph_mode=wp.JaxCallableGraphMode.NONE,
            )

        primal = bind(forward, {"states": xs.shape})
        if not gradients:
            return primal, None

        seeds = wp.zeros((horizon + 1, n, nx), dtype=float)
        gq = wp.zeros_like(d.qpos, requires_grad=False)
        gv = wp.zeros_like(d.qvel, requires_grad=False)

        def reverse():
            load(True)
            wp.launch(_add_cost_gradient, dim, [seeds, remaining, stride, gq, gv])
            with wp.Tape() as tape:
                mjw.step(m, d, out, bc=bc)
            tape.backward(grads={out.qpos: wp.clone(gq), out.qvel: wp.clone(gv)})
            wp.copy(gq, d.qpos.grad)
            wp.copy(gv, d.qvel.grad)
            tape.zero()
            wp.launch(_decrement, 1, [remaining])

        backward_graph = capture(reverse, 1)

        def backward(
            states: Tensor, controls: Tensor, gradients: Tensor, dq: Matrix, dv: Matrix
        ):
            # JAX may schedule other evaluations between these two calls.
            wp.copy(xs, states)
            wp.copy(us, controls)
            wp.copy(seeds, gradients)
            gq.zero_()
            gv.zero_()
            remaining.fill_(steps)
            wp.capture_launch(backward_graph)
            wp.copy(dq, gq)
            wp.copy(dv, gv)

        return primal, bind(backward, {"dq": gq.shape, "dv": gv.shape})

    return operators, (m, d, out, bc)
