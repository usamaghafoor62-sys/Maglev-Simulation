"""Physics-only PINN for the supplied Euler--Bernoulli maglev guideway.

EI*Z_xxxx + c*Z_t + m*Z_tt = F(x,t), 0 <= x <= 1, 0 <= t <= 4.
Z(x,0)=sin(pi*x), Z_t(x,0)=0; Z=Z_xx=0 at x=0 and x=1.
Loss = w_de*PDE + w_initial*IC + w_boundary*BC (each is a mean square).
Defaults from the working attachment: weights 3000, 2000, 2500.

Adapted from the supplied fluid PINN: same Tanh hidden network, initialization,
float64, Adam/scheduler, L-BFGS, and physics-only checkpoint selection.
Higgs-style post-training plots and error statistics are adapted to real Z(x,t).
Exact solution values are used only after training for error assessment.
The prescribed forcing and initial/boundary data are part of the PDE problem.

Install: pip install numpy scipy matplotlib torch
Run:     python maglev_physics_only_pinn.py --no-show
Replot saved arrays (NO training or inference):
  python maglev_physics_only_pinn.py --plot-only --output-dir maglev_physics_only_results --no-show
Add these diagnostics to an existing trained checkpoint (NO retraining):
  python maglev_physics_only_pinn.py --evaluate-only --output-dir maglev_physics_only_results --no-show
Notebook: main(['--plot-only', '--output-dir', 'maglev_physics_only_results'])
Retains attachment defaults: 8 hidden layers, width 30, 8000 Adam epochs,
1000 L-BFGS steps, 8000 PDE/3000 IC/3500 boundary-time samples.
Keep plot_data.npz for all replots. It contains solutions, profile values,
errors, PDE/IC/BC residuals, loss histories, stages, and actual loss weights.
No CSV/Excel tables are exported.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import torch
from torch import nn

P = dict(m=0.5, c=0.1, EI=1.0)
L1, L2, T = 0.0, 1.0, 4.0
BC_NAMES = ['Z(0,t)', 'Z_xx(0,t)', 'Z(1,t)', 'Z_xx(1,t)']
IC_NAMES = ['Z(x,0)-sin(pi*x)', 'Z_t(x,0)']


def forcing(xt):
    """Specified external load, evaluated with physical x and t coordinates."""
    x, t = xt[:, 0:1], xt[:, 1:2]
    return ((P['EI']*torch.pi**4-P['m'])*torch.sin(torch.pi*x)*torch.cos(t)
            - P['c']*torch.sin(torch.pi*x)*torch.sin(t))


def initial_displacement(x):
    return torch.sin(torch.pi*x)


def initial_velocity(x):
    return torch.zeros_like(x)


def exact_solution(x, t):
    """Analytical reference; called in post-training evaluation only."""
    return np.sin(np.pi*x)*np.cos(t)


class MaglevPINN(nn.Module):
    def __init__(self, width, layers, scale):
        super().__init__()
        self.register_buffer('scale', torch.as_tensor(scale).reshape(1, 1))
        modules = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(layers-1):
            modules += [nn.Linear(width, width), nn.Tanh()]
        modules += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*modules)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, xt):
        coordinates = torch.cat((2*(xt[:, 0:1]-L1)/(L2-L1)-1,
                                 2*xt[:, 1:2]/T-1), dim=1)
        return self.net(coordinates)*self.scale


def gradient(y, xt, create_graph=True):
    return torch.autograd.grad(y, xt, torch.ones_like(y),
                               create_graph=create_graph, retain_graph=True)[0]


def derivatives(model, xt, create_graph=True):
    """Physical derivatives: normalization chain factors are handled by autograd.

    Intermediate derivatives ALWAYS retain their differentiable graph. In
    monitoring/evaluation, only the final derivatives may use create_graph=False.
    """
    z = model(xt)
    first = gradient(z, xt, True)
    zx, zt = first[:, 0:1], first[:, 1:2]
    zxx = gradient(zx, xt, True)[:, 0:1]
    zxxx = gradient(zxx, xt, True)[:, 0:1]
    zxxxx = gradient(zxxx, xt, create_graph)[:, 0:1]
    ztt = gradient(zt, xt, create_graph)[:, 1:2]
    return z, zt, ztt, zxx, zxxxx


def residuals(xt, zt, ztt, zxxxx):
    """Single original PDE; no auxiliary compatibility residuals or data loss."""
    return P['EI']*zxxxx+P['c']*zt+P['m']*ztt-forcing(xt)


def ic_tensor(model, coordinates, create_graph=True):
    xt = coordinates.detach().clone().requires_grad_(True)
    z = model(xt)
    zt = gradient(z, xt, create_graph)[:, 1:2]
    return torch.cat((z-initial_displacement(xt[:, 0:1]),
                      zt-initial_velocity(xt[:, 0:1])), dim=1)


def bc_tensor(model, coordinates, create_graph=True):
    """Rows: each sampled time. Columns: left Z, left Z_xx, right Z, right Z_xx.

    The coordinates contain all left-boundary points followed by right points
    at matching times. The supplied MATLAB example has zero prescribed values.
    """
    xt = coordinates.detach().clone().requires_grad_(True)
    z = model(xt)
    zx = gradient(z, xt, True)[:, 0:1]
    zxx = gradient(zx, xt, create_graph)[:, 0:1]
    n = len(xt)//2
    return torch.cat((z[:n], zxx[:n], z[n:], zxx[n:]), dim=1)


def initial_points(n, device, fixed=False):
    x = (torch.linspace(L1, L2, n, device=device).reshape(-1, 1) if fixed else
         torch.cat((L1+(L2-L1)*torch.rand(n-2, 1, device=device),
                    torch.tensor([[L1], [L2]], device=device)), dim=0))
    return torch.cat((x, torch.zeros_like(x)), dim=1)


def boundary_points(n, device, fixed=False):
    t = (torch.linspace(0, T, n, device=device).reshape(-1, 1) if fixed else
         torch.cat((T*torch.rand(n-2, 1, device=device),
                    torch.tensor([[0.0], [T]], device=device)), dim=0))
    return torch.cat((torch.cat((torch.full_like(t, L1), t), dim=1),
                      torch.cat((torch.full_like(t, L2), t), dim=1)), dim=0)


def collocation(n, device):
    # Retain the original half-uniform/half-cubic spatial sampling, now with
    # independent uniform times. Both spatial ends and time ends are included.
    a = n//2
    x = torch.cat((torch.rand(a, 1, device=device),
                   torch.rand(n-a, 1, device=device).pow(3)), dim=0)
    xt = torch.cat((L1+(L2-L1)*x, T*torch.rand(n, 1, device=device)), dim=1)
    corners = torch.tensor([[L1, 0.0], [L2, 0.0], [L1, T], [L2, T]], device=device)
    return torch.cat((xt, corners), dim=0)


def compute_loss(model, xf, xi, xb, w_de=3000.0, w_initial=2000.0,
                 w_boundary=2500.0, create_graph=True):
    """Three physics objective terms; exact reference values never enter here.

    IC is the mean across its two conditions. BC is the mean across its four
    conditions. Thus the requested weights apply to each complete group.
    """
    xt = xf.detach().clone().requires_grad_(True)
    _, zt, ztt, _, zxxxx = derivatives(model, xt, create_graph)
    loss_de = residuals(xt, zt, ztt, zxxxx).square().mean()
    loss_ic = ic_tensor(model, xi, create_graph).square().mean()
    loss_bc = bc_tensor(model, xb, create_graph).square().mean()
    return (w_de*loss_de+w_initial*loss_ic+w_boundary*loss_bc,
            loss_de, loss_ic, loss_bc)


def train_physics(model, args, out, device):
    history, monitoring = [], []
    best = float('inf')
    start = time.time()
    # Fixed label-free monitor; checkpoint decisions use only PDE/IC/BC losses.
    q = torch.linspace(0, 1, 23, device=device)
    x, t = torch.meshgrid(q, q, indexing='ij')
    monitor_x = torch.cat((torch.stack((L1+(L2-L1)*x, T*t), dim=-1).reshape(-1, 2),
                           torch.stack((L1+(L2-L1)*x.pow(3), T*t), dim=-1).reshape(-1, 2)))
    monitor_i = initial_points(257, device, fixed=True)
    monitor_b = boundary_points(257, device, fixed=True)

    def select_checkpoint(step):
        nonlocal best
        scores = compute_loss(model, monitor_x, monitor_i, monitor_b,
                              args.w_de, args.w_initial, args.w_boundary,
                              create_graph=False)
        values = [float(v.detach()) for v in scores]
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite physics-only monitoring loss.')
        monitoring.append([step]+values)
        if values[0] < best:
            best = values[0]
            torch.save(model.state_dict(), out/'best_model.pt')
            (out/'checkpoint_selection.json').write_text(json.dumps(dict(
                criterion='Fixed PDE residual points plus prescribed IC and BC',
                total=best, PDE=values[1], initial=values[2], boundary=values[3],
                step=step, reference_data_used=False), indent=2))

    def record(stage, values):
        row = [stage]+[float(v.detach()) for v in values]
        if not np.isfinite(row[1:]).all():
            raise FloatingPointError('Nonfinite training loss.')
        history.append(row)
        if len(history)==1 or len(history)%25==0:
            select_checkpoint(len(history))
        return row

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=300, factor=0.5, min_lr=1e-6)
    for epoch in range(1, args.adam_epochs+1):
        xf = collocation(args.n_collocation, device)
        xi = initial_points(args.n_initial, device)
        xb = boundary_points(args.n_boundary, device)
        optimizer.zero_grad(set_to_none=True)
        values = compute_loss(model, xf, xi, xb, args.w_de, args.w_initial, args.w_boundary)
        values[0].backward()
        optimizer.step()
        scheduler.step(float(values[0].detach()))
        row = record('Adam', values)
        if epoch==1 or epoch%200==0:
            print(f'Adam {epoch}/{args.adam_epochs}: Total={row[1]:.3e}, '
                  f'PDE={row[2]:.3e}, IC={row[3]:.3e}, BC={row[4]:.3e}', flush=True)

    if args.lbfgs_steps:
        fixed_x = collocation(args.n_collocation, device)
        fixed_i = initial_points(args.n_initial, device)
        fixed_b = boundary_points(args.n_boundary, device)
        optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0,
            max_iter=1, max_eval=25, history_size=50, tolerance_grad=1e-10,
            tolerance_change=1e-12, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad(set_to_none=True)
            values = compute_loss(model, fixed_x, fixed_i, fixed_b,
                                  args.w_de, args.w_initial, args.w_boundary)
            if not torch.isfinite(values[0]):
                raise FloatingPointError('Nonfinite L-BFGS loss.')
            values[0].backward()
            return values[0]

        for step in range(1, args.lbfgs_steps+1):
            optimizer.step(closure)
            values = compute_loss(model, fixed_x, fixed_i, fixed_b,
                                  args.w_de, args.w_initial, args.w_boundary,
                                  create_graph=False)
            row = record('L-BFGS', values)
            if step==1 or step%100==0:
                print(f'L-BFGS {step}/{args.lbfgs_steps}: Total={row[1]:.3e}, '
                      f'PDE={row[2]:.3e}, IC={row[3]:.3e}, BC={row[4]:.3e}', flush=True)
    select_checkpoint(len(history))
    torch.save(model.state_dict(), out/'last_model.pt')
    # Retain the training record internally; no tables are exported or displayed.
    np.savez(out/'training_history.npz',
             stage=np.asarray([row[0] for row in history]),
             losses=np.asarray([row[1:] for row in history], dtype=float),
             monitor=np.asarray(monitoring, dtype=float),
             columns=np.asarray(['total', 'PDE', 'initial', 'boundary']),
             weights=np.asarray([args.w_de, args.w_initial, args.w_boundary]))
    model.load_state_dict(torch.load(out/'best_model.pt', map_location=device, weights_only=True))
    print(f'Training finished in {time.time()-start:.1f}s; '
          f'selected physics-only monitor loss={best:.3e}', flush=True)
    return history


def evaluate(model, coordinates, device):
    """Evaluate displacement only; training derivatives are unchanged."""
    preds = []
    with torch.no_grad():
        for chunk in np.array_split(coordinates, max(1, int(np.ceil(len(coordinates)/256)))):
            xt = torch.as_tensor(chunk, device=device)
            preds.append(model(xt).cpu().numpy())
    return np.vstack(preds).ravel()


def evaluate_residual(model, coordinates, device, batch_size=128):
    """Post-training original PDE residual; autograd stays enabled."""
    values = []
    for chunk in np.array_split(coordinates, max(1, int(np.ceil(len(coordinates)/batch_size)))):
        xt = torch.as_tensor(chunk, device=device).requires_grad_(True)
        _, zt, ztt, _, zxxxx = derivatives(model, xt, create_graph=False)
        values.append(residuals(xt, zt, ztt, zxxxx).detach().cpu().numpy())
    return np.vstack(values).ravel()


def field_metrics(exact, predicted):
    """Higgs real-field metrics; identity R2 differs from regression-fit R2."""
    a, b = np.asarray(exact).ravel(), np.asarray(predicted).ravel()
    error = b-a
    ac, bc = a-a.mean(), b-b.mean()
    ss_a, ss_b = float(ac@ac), float(bc@bc)
    cross = float(ac@bc)
    slope = cross/ss_a if ss_a>0 else np.nan
    intercept = float(b.mean()-slope*a.mean())
    pearson = cross/np.sqrt(ss_a*ss_b) if ss_a>0 and ss_b>0 else np.nan
    identity = 1-float(error@error)/ss_a if ss_a>0 else np.nan
    fit = 1-float(np.sum((b-(slope*a+intercept))**2))/ss_b if ss_a>0 and ss_b>0 else np.nan
    norm = float(np.linalg.norm(a))
    values = dict(MSE=float(np.mean(error**2)), RMSE=float(np.sqrt(np.mean(error**2))),
                  MAE=float(np.mean(abs(error))), Maximum_AE=float(np.max(abs(error))),
                  R2_identity=identity, Relative_L2=float(np.linalg.norm(error))/norm if norm>0 else np.nan,
                  Pearson_r=pearson, R2_fit=fit, regression_slope=slope, regression_intercept=intercept)
    return {key: float(value) if np.isfinite(value) else None for key, value in values.items()}


def save_plot_data(model, args, out, device):
    """Evaluate once, save everything; every plot then reads only this archive."""
    x, t = np.linspace(L1, L2, args.n_x), np.linspace(0, T, args.n_t)
    X, TT = np.meshgrid(x, t, indexing='xy')  # ALL field arrays have shape (nt,nx).
    prediction = evaluate(model, np.column_stack((X.ravel(), TT.ravel())), device).reshape(X.shape)
    reference = exact_solution(X, TT)
    error = prediction-reference

    # Evaluate profiles at the requested times themselves, without snapping to a grid.
    times = np.asarray(args.slice_times, dtype=float)
    PX, PT = np.meshgrid(x, times, indexing='xy')
    profiles = evaluate(model, np.column_stack((PX.ravel(), PT.ravel())), device).reshape(PX.shape)
    profiles_exact = exact_solution(PX, PT)

    # Residual diagnostics use their own saved grid to control derivative cost.
    rx, rt = np.linspace(L1, L2, args.n_residual_x), np.linspace(0, T, args.n_residual_t)
    RX, RT = np.meshgrid(rx, rt, indexing='xy')
    residual = evaluate_residual(model, np.column_stack((RX.ravel(), RT.ravel())), device).reshape(RX.shape)
    ic = ic_tensor(model, initial_points(args.n_x, device, fixed=True), False).detach().cpu().numpy()
    bc = bc_tensor(model, boundary_points(args.n_t, device, fixed=True), False).detach().cpu().numpy()

    losses, stages, monitor = np.empty((0, 4)), np.asarray([], dtype=str), np.empty((0, 5))
    weights = np.asarray([args.w_de, args.w_initial, args.w_boundary], dtype=float)
    if (out/'training_history.npz').exists():
        with np.load(out/'training_history.npz', allow_pickle=False) as history:
            losses, stages = history['losses'].copy(), history['stage'].copy()
            monitor = history['monitor'].copy()
            if 'weights' in history.files:
                weights = history['weights'].copy()
    else:
        print('No saved training history: solution/error plots are available; loss plots cannot be reconstructed.', flush=True)
    if losses.ndim!=2 or losses.shape[1]!=4 or stages.shape!=(len(losses),):
        raise ValueError('Training history must contain total/PDE/IC/BC columns and matching stages.')
    weighted = losses[:, 1:]*weights
    if len(losses) and not np.allclose(losses[:, 0], weighted.sum(axis=1), rtol=1e-8, atol=1e-12):
        raise ValueError('Saved history and saved weights disagree. Use the matching configuration/history files.')
    ratios = np.full_like(weighted, np.nan)
    np.divide(weighted, losses[:, 0:1], out=ratios, where=losses[:, 0:1]>0)
    arrays_to_check = [prediction, reference, profiles, residual, ic, bc, losses, weights]
    if not all(np.isfinite(a).all() for a in arrays_to_check):
        raise FloatingPointError('Nonfinite post-training values; diagnostics were not saved.')
    config = (out/'configuration.json').read_text() if (out/'configuration.json').exists() else '{}'
    np.savez_compressed(out/'plot_data.npz', schema_version=np.asarray(2),
        grid_orientation=np.asarray('t,x'), x=x, t=t, X=X, T=TT,
        Z_exact=reference, Z_pred=prediction, reference=reference, prediction=prediction,
        signed_error=error, absolute_error=abs(error), squared_error=error**2,
        mse_vs_time=np.mean(error**2, axis=1), mse_vs_position=np.mean(error**2, axis=0),
        profile_x=x, profile_times=times, profile_exact=profiles_exact, profile_prediction=profiles,
        profile_absolute_error=abs(profiles-profiles_exact),
        residual_x=rx, residual_t=rt, residual_X=RX, residual_T=RT, residual=residual,
        initial_residual=ic, boundary_residual=bc, initial_names=np.asarray(IC_NAMES),
        boundary_names=np.asarray(BC_NAMES), history_losses=losses, history_stages=stages,
        history_columns=np.asarray(['total', 'PDE', 'initial', 'boundary']),
        physics_monitor=monitor, loss_weights=weights, weighted_losses=weighted,
        weighted_loss_ratios=ratios, configuration_json=np.asarray(config))
    print('Saved all solutions, errors, residuals and loss histories in:', (out/'plot_data.npz').resolve(), flush=True)


def write_validation_report(data, out):
    metrics = field_metrics(data['Z_exact'], data['Z_pred'])
    report = {'field': 'Z(x,t)', 'grid_orientation': 'rows=time; columns=position',
              'grid_metrics': metrics, 'training_reference_labels_used': False,
              'loss_weights': data['loss_weights'].tolist(),
              'PDE_residual_RMSE': float(np.sqrt(np.mean(data['residual']**2))),
              'PDE_residual_MaxAbs': float(np.max(abs(data['residual']))),
              'IC_MaxAbs': float(np.max(abs(data['initial_residual']))),
              'BC_MaxAbs': float(np.max(abs(data['boundary_residual']))),
              'profiles': []}
    for ti, exact, pred in zip(data['profile_times'], data['profile_exact'], data['profile_prediction']):
        report['profiles'].append(dict(t=float(ti), **field_metrics(exact, pred)))
    (out/'validation_metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    lines = ['Maglev guideway: post-training comparison for Z(x,t)',
             'Exact interior values are used for assessment only.',
             'Undefined statistics (for constant/zero references) are reported as undefined.']
    for name, value in metrics.items():
        lines.append(f'{name}: {value:.10e}' if value is not None else f'{name}: undefined')
    for name in ['PDE_residual_RMSE', 'PDE_residual_MaxAbs', 'IC_MaxAbs', 'BC_MaxAbs']:
        lines.append(f'{name}: {report[name]:.10e}')
    text_report = '\n'.join(lines)+'\n'
    (out/'validation_metrics.txt').write_text(text_report)
    print('\n'+text_report, flush=True)
    return metrics


def plot_results(out, no_show=False):
    """Pure saved-array plotting: no model, training, inference, or autograd calls.

    A single plot_data.npz suffices, even without checkpoints/configuration.
    Replotting regenerates all figures and the text/JSON error statistics.
    """
    out = Path(out)
    with np.load(out/'plot_data.npz', allow_pickle=False) as archive:
        d = {key: archive[key].copy() for key in archive.files}
    if int(d.get('schema_version', 0))<2:
        raise ValueError('This archive contains the older solution-only data. Run --evaluate-only once '
                         'with the saved checkpoint to add diagnostics; no retraining is needed.')
    x, t, X, TT = d['x'], d['t'], d['X'], d['T']
    exact, pred, ae, error = d['Z_exact'], d['Z_pred'], d['absolute_error'], d['signed_error']
    met = write_validation_report(d, out)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out/(name+'.png'), dpi=300, bbox_inches='tight')
        fig.savefig(out/(name+'.pdf'), bbox_inches='tight')
        if no_show:
            plt.close(fig)

    def decorate(ax, xlabel, ylabel, title=''):
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.grid(True, alpha=.3)

    def log_if_positive(ax, values):
        if np.any(np.asarray(values)>0):
            ax.set_yscale('log', nonpositive='mask')

    def levels(values):
        low, high = float(np.min(values)), float(np.max(values))
        if high==low:
            padding = .05*max(abs(low), 1e-12)
            low, high = low-padding, high+padding
        return np.linspace(low, high, 61)

    def stage_lines(ax):
        stage = d['history_stages']
        for i in np.flatnonzero(stage[1:]!=stage[:-1])+1:
            ax.axvline(i+.5, color='grey', ls=':', lw=1, label='Adam / L-BFGS')

    # 1. Original raw losses and weighted total.
    h = d['history_losses']
    if len(h):
        steps = np.arange(1, len(h)+1)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for j, name in enumerate(['Weighted total', 'PDE (raw)', 'IC (raw)', 'BC (raw)']):
            ax.plot(steps, h[:, j], lw=1.4, label=name)
        log_if_positive(ax, h); stage_lines(ax)
        decorate(ax, 'Recorded optimizer step', 'Loss', 'Maglev PINN training')
        ax.legend(); save(fig, '01_training_losses')

    # 2. Exact and PINN LINES at the exact requested times, with error profiles.
    times, px = d['profile_times'], d['profile_x']
    nc = min(3, len(times)); nr = int(np.ceil(len(times)/nc))
    for is_error, filename in [(False, '02_solution_profiles'), (True, '02_absolute_error_profiles')]:
        fig, axes = plt.subplots(nr, nc, figsize=(5*nc, 3.8*nr), squeeze=False)
        for i, ax in enumerate(axes.flat):
            if i>=len(times):
                ax.set_visible(False); continue
            if is_error:
                ax.plot(px, d['profile_absolute_error'][i], 'C3-', lw=2)
            else:
                ax.plot(px, d['profile_exact'][i], 'k-', lw=2.2, label='Exact')
                ax.plot(px, d['profile_prediction'][i], 'r--', lw=1.8, label='PINN')
                ax.legend()
            decorate(ax, r'$x$', 'Absolute error' if is_error else r'$Z(x,t)$', f't = {times[i]:g}')
        save(fig, filename)

    # 3. Surface comparisons with common solution color and z scales.
    lower, upper = float(min(exact.min(), pred.min())), float(max(exact.max(), pred.max()))
    pad = .05*(upper-lower) if upper>lower else .05*max(abs(lower), 1.)
    panels = [(exact, 'Exact displacement', 'viridis'), (pred, 'PINN displacement', 'viridis'),
              (ae, 'Absolute displacement error', 'magma')]
    fig = plt.figure(figsize=(18, 5.5))
    for i, (values, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(1, 3, i+1, projection='3d')
        options = dict(vmin=lower, vmax=upper) if i<2 else {}
        surface = ax.plot_surface(X, TT, values, cmap=cmap, linewidth=0, **options)
        if i<2:
            ax.set_zlim(lower-pad, upper+pad)
        ax.set(xlabel='x', ylabel='t', zlabel='Z' if i<2 else 'Absolute error', title=title)
        ax.view_init(elev=30, azim=45)
        fig.colorbar(surface, ax=ax, shrink=.6, pad=.10)
    save(fig, '03_Z_3d_comparison')

    # 4. Contours, using identical color levels for exact and predicted solutions.
    shared_levels = levels(np.concatenate((exact.ravel(), pred.ravel())))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharex=True, sharey=True)
    for i, (ax, (values, title, cmap)) in enumerate(zip(axes, panels)):
        im = ax.contourf(X, TT, values, levels=shared_levels if i<2 else levels(values), cmap=cmap)
        ax.set(xlabel='x', title=title); fig.colorbar(im, ax=ax)
    axes[0].set_ylabel('t'); save(fig, '04_Z_contour_comparison')

    # 5. Signed-error distribution and descriptive Gaussian reference.
    v = error.ravel(); mu, sigma = float(v.mean()), float(v.std(ddof=1))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    _, bins, _ = ax.hist(v, bins=60, density=True, color='steelblue', alpha=.72,
                         edgecolor='white', label='Signed errors')
    if sigma>0:
        z = np.linspace(bins[0], bins[-1], 500)
        ax.plot(z, stats.norm.pdf(z, loc=mu, scale=sigma), 'r-', lw=2, label='Gaussian reference')
    ax.axvline(0, color='k', ls='--')
    decorate(ax, 'PINN minus exact displacement', 'Probability density', f'Error distribution: mean={mu:.2e}, std={sigma:.2e}')
    ax.legend(); save(fig, '05_error_histogram')

    # 6/8. Correct axes for arrays stored as (nt,nx).
    for q, values, xlabel, ylabel, filename in [
            (t, d['mse_vs_time'], 'Time t', 'MSE averaged over space', '06_mse_vs_time'),
            (x, d['mse_vs_position'], 'Position x', 'MSE averaged over time', '08_mse_vs_position')]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(q, values, 'C0-', lw=2)
        log_if_positive(ax, values); decorate(ax, xlabel, ylabel)
        save(fig, filename)

    # 7. Original PDE residual: one residual for this real single-field model.
    residual = d['residual']; ar = abs(residual)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.contourf(d['residual_X'], d['residual_T'], ar, levels=levels(ar), cmap='magma')
    ax.set(xlabel='x', ylabel='t', title=r'$|EI Z_{xxxx}+c Z_t+m Z_{tt}-F|$')
    fig.colorbar(im, ax=ax, label='Absolute PDE residual'); save(fig, '07_PDE_residual_contour')

    # 9. Absolute residual histogram and descriptive summary, as in Higgs.
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={'height_ratios': [3, 1]})
    axes[0].hist(ar.ravel(), bins=60, density=True, color='C0', alpha=.75, edgecolor='white')
    axes[0].set_yscale('log', nonpositive='mask')
    decorate(axes[0], 'Absolute PDE residual', 'Probability density', 'PDE residual distribution')
    axes[1].axis('off')
    axes[1].text(.05, .9, f'Points: {ar.size}\nMean |R|: {ar.mean():.3e}    Std |R|: {ar.std():.3e}\n'
                 f'Maximum |R|: {ar.max():.3e}    Median |R|: {np.median(ar):.3e}',
                 transform=axes[1].transAxes, va='top', fontsize=11)
    save(fig, '09_PDE_residual_distribution')

    # 10. Additional Q-Q view of signed errors (descriptive, no normality claim).
    theory, ordered = stats.probplot(v, dist='norm', fit=False)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(theory, ordered, s=5, alpha=.4, rasterized=True, label='Signed error quantiles')
    ax.plot(theory, mu+sigma*np.asarray(theory), 'r-', label='Gaussian reference (sample mean/std)')
    decorate(ax, 'Standard normal theoretical quantile', 'Ordered signed error', 'Error Q-Q plot')
    ax.legend(); save(fig, '10_error_QQ')

    # 11. Absolute error versus magnitude and mean error in magnitude bins.
    mag, err = abs(exact).ravel(), ae.ravel()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im = axes[0].scatter(mag, err, c=err, cmap='viridis', s=4, alpha=.4, rasterized=True)
    decorate(axes[0], 'Absolute exact displacement', 'Absolute error', 'Error versus solution magnitude')
    fig.colorbar(im, ax=axes[0], label='Absolute error')
    if mag.max()>mag.min():
        edges = np.linspace(mag.min(), mag.max(), 21)
        index = np.minimum(np.searchsorted(edges, mag, side='right')-1, len(edges)-2)
        centers, means = [], []
        for i in range(len(edges)-1):
            mask = index==i
            if mask.any():
                centers.append(.5*(edges[i]+edges[i+1])); means.append(err[mask].mean())
    else:
        centers, means = [mag[0]], [err.mean()]
    axes[1].plot(centers, means, 'ro-', lw=2)
    decorate(axes[1], 'Absolute exact displacement', 'Mean absolute error', 'Binned mean error')
    save(fig, '11_error_correlation')

    # 12/14. Ratios AND magnitudes use the ACTUAL recorded maglev weights.
    if len(h):
        for values, ylabel, filename, logarithmic in [
                (d['weighted_loss_ratios'], 'Fraction of total weighted loss', '12_weighted_loss_ratios', False),
                (d['weighted_losses'], 'Weighted loss', '14_weighted_training_losses', True)]:
            fig, ax = plt.subplots(figsize=(10, 5.5))
            for j, (weight, name) in enumerate(zip(d['loss_weights'], ['PDE', 'IC', 'BC'])):
                label = f'{weight:g} L_{name}' + (' / L_total' if not logarithmic else '')
                ax.plot(steps, values[:, j], lw=1.8, label=label)
            if logarithmic:
                ax.plot(steps, h[:, 0], 'k-', lw=1, label='Total'); log_if_positive(ax, h)
            stage_lines(ax); decorate(ax, 'Recorded optimizer step', ylabel)
            ax.legend(); save(fig, filename)

    # 13. Regression: identity agreement and fitted correlation kept distinct.
    fig, ax = plt.subplots(figsize=(8, 6))
    a, b = exact.ravel(), pred.ravel()
    ax.scatter(a, b, s=5, alpha=.3, color='C0', rasterized=True, label='PINN')
    line = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 200)
    ax.plot(line, line, 'k--', lw=1.8, label='Identity')
    if met['regression_slope'] is not None:
        ax.plot(line, met['regression_slope']*line+met['regression_intercept'], 'r-', lw=1.8,
                label=f'Fit: {met["regression_slope"]:.5f}x{met["regression_intercept"]:+.2e}')
    def number(value):
        return f'{value:.6f}' if value is not None else 'undefined'
    decorate(ax, 'Exact displacement', 'PINN displacement',
             f'Identity R²={number(met["R2_identity"])}; r={number(met["Pearson_r"])}; fit R²={number(met["R2_fit"])}')
    ax.legend(); save(fig, '13_regression_comparison')

    # 15. The two IC and four simply-supported BC errors, separately.
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    conditions = [(x, d['initial_residual'][:, j], str(n), 'x') for j, n in enumerate(d['initial_names'])]
    conditions += [(t, d['boundary_residual'][:, j], str(n), 't') for j, n in enumerate(d['boundary_names'])]
    for ax, (q, values, name, axis) in zip(axes.flat, conditions):
        ax.plot(q, abs(values), lw=1.6)
        log_if_positive(ax, abs(values)); decorate(ax, axis, 'Absolute condition residual', name)
    save(fig, '15_initial_boundary_errors')
    print('Figures and metrics regenerated from saved arrays only.', flush=True)
    if not no_show:
        plt.show()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', default='maglev_physics_only_results')
    parser.add_argument('--adam-epochs', type=int, default=8000)
    parser.add_argument('--lbfgs-steps', type=int, default=1000)
    parser.add_argument('--n-collocation', type=int, default=15000)
    parser.add_argument('--n-initial', type=int, default=5000, help='Number of initial-line points, including ends.')
    parser.add_argument('--n-boundary', type=int, default=6500, help='Number of times at EACH spatial boundary.')
    parser.add_argument('--n-x', type=int, default=101, help='Evaluation spatial grid size; no training labels.')
    parser.add_argument('--n-t', type=int, default=101, help='Evaluation time grid size; no training labels.')
    parser.add_argument('--slice-times', type=float, nargs='+', default=[0., 1., 2., 3., 4.],
                        help='Times for directly evaluated exact/PINN profiles; used when evaluating a model.')
    parser.add_argument('--n-residual-x', type=int, default=51, help='PDE diagnostic grid size in x.')
    parser.add_argument('--n-residual-t', type=int, default=51, help='PDE diagnostic grid size in t.')
    parser.add_argument('--width', type=int, default=120)
    parser.add_argument('--layers', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--w-de', '--w-residual', dest='w_de', type=float, default=5000.0)
    parser.add_argument('--w-initial', type=float, default=3500.0)
    parser.add_argument('--w-boundary', type=float, default=4000.0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true', help='Load the selected physics-only checkpoint; never retrain.')
    args, _ = parser.parse_known_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot_results(out, args.no_show)
        return
    if args.evaluate_only:
        config = json.loads((out/'configuration.json').read_text())
        for k, v in config['arguments'].items():
            if k not in ['output_dir', 'no_show', 'plot_only', 'evaluate_only', 'device', 'threads', 'n_x', 'n_t',
                          'slice_times', 'n_residual_x', 'n_residual_t']:
                setattr(args, k, v)
        P.update(config['parameters'])
    if (min(args.n_collocation, args.n_initial, args.n_boundary, args.n_x, args.n_t, args.n_residual_x, args.n_residual_t)<2
            or min(args.width, args.layers, args.threads)<1
            or not np.isfinite([args.w_de, args.w_initial, args.w_boundary, args.lr]).all()
            or min(args.w_de, args.w_initial, args.w_boundary, args.lr)<=0
            or min(args.adam_epochs, args.lbfgs_steps)<0
            or args.adam_epochs+args.lbfgs_steps==0):
        parser.error('Use positive weights/rate/sizes, at least two grid points, and at least one training step.')
    if not np.isfinite(args.slice_times).all() or min(args.slice_times)<0 or max(args.slice_times)>T:
        parser.error('Profile times must lie in [0,4].')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    print(f'Physics-only maglev PINN: {P}; domain=[0,1] x [0,4]; device={device}', flush=True)
    print(f'Loss = {args.w_de:g}*PDE + {args.w_initial:g}*IC + {args.w_boundary:g}*BC', flush=True)
    model = MaglevPINN(args.width, args.layers, np.ones(1)).to(device)
    if args.evaluate_only:
        model.load_state_dict(torch.load(out/'best_model.pt', map_location=device, weights_only=True))
    else:
        (out/'configuration.json').write_text(json.dumps(dict(
            parameters=P, arguments=vars(args), domain=dict(x=[L1, L2], t=[0, T]),
            network_input=['x', 't'], network_output=['Z'], output_scales=[1.0],
            training_terms=['PDE', 'initial', 'boundary'],
            PDE='EI*Z_xxxx+c*Z_t+m*Z_tt-F(x,t)=0',
            initial_conditions=IC_NAMES, boundary_conditions=BC_NAMES,
            loss_definition='w_de*mean(r_PDE^2)+w_initial*mean(r_IC^2)+w_boundary*mean(r_BC^2)',
            checkpoint_criterion='Fixed PDE, IC and BC monitor only',
            reference_data_used_in_training=False), indent=2))
        train_physics(model, args, out, device)
    print('\nTraining is complete. Evaluating against the exact solution only now.', flush=True)
    save_plot_data(model, args, out, device)
    plot_results(out, args.no_show)
    print('Results saved in:', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
