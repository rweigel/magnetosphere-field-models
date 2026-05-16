import os

import utilrsw

from src.constants import R_E
from src.metrics import metrics
from src.util import model_name_short


def apply_mask(b_dict, satellite_df, mask):
  import numpy
  mask_array = numpy.asarray(mask, dtype=bool)
  expected_rows = len(b_dict['times'])

  if len(satellite_df) == expected_rows + 1:
    # Old cache has off-by-one in times
    satellite_df = satellite_df.iloc[:expected_rows]

  if len(mask_array) != expected_rows:
    raise ValueError(f"mask has {len(mask_array)} rows but b_dict has {expected_rows} times")

  masked_b_dict = {}
  for key, value in b_dict.items():
    if key == 'b_metrics' or key == 'db_metrics':
      continue
    if key == 'times':
      masked_b_dict[key] = [time for time, keep in zip(value, mask_array) if keep]
      continue
    if key == 'b_models' or key == 'db_models':
      masked_b_dict[key] = {model: values[mask_array] for model, values in value.items()}
      continue
    if key == 'positions' or key == 'b_meas' or key == 'db_meas':
      masked_b_dict[key] = value[mask_array]
      continue
    masked_b_dict[key] = value

  b_dict = masked_b_dict
  satellite_df = satellite_df[mask_array]

  print(f"  Computing metrics for masked data with {len(b_dict['times'])} points (mask keeps {numpy.mean(mask_array)*100:.2f}% of data)")
  b_dict['b_metrics'] = metrics(b_dict['b_meas'], b_dict['b_models'])
  b_dict['db_metrics'] = metrics(b_dict['db_meas'], b_dict['db_models'])

  return b_dict, satellite_df


def plots(b_dict, satellite_df, out_dir, title="", figsize=(8.5, 12)):

  if False:
    mask = satellite_df['symh[nT]'].between(-100, -50).to_numpy()
    plot(b_dict, satellite_df, out_dir, mask=mask, db=False, title=title, figsize=figsize)
    plot(b_dict, satellite_df, out_dir, mask=mask, db=True, title=title, figsize=figsize)

  plot(b_dict, satellite_df, out_dir, db=False, title=title, figsize=figsize)
  plot(b_dict, satellite_df, out_dir, db=True, title=title, figsize=figsize)
  t = list(b_dict['times'])

  return
  # Create one plot per day.
  years = sorted(set(ti.year for ti in t))
  months = sorted(set(ti.month for ti in t))
  for year in years:
    for month in months:
      for day in range(1, 32):
        mask = [ti.year == year and ti.month == month and ti.day == day for ti in t]
        if not any(mask):
          continue
        out_subdir = os.path.join(out_dir, 'figures')
        kwargs = {
          "mask": mask,
          "mask_suffix": "",
          "mask_prefix": f"{year}-{month:02d}-{day:02d}_",
          "title": title,
          "figsize": figsize
        }
        plot(b_dict, satellite_df, out_subdir, db=False, **kwargs)
        plot(b_dict, satellite_df, out_subdir, db=True, **kwargs)


def plot(b_dict, satellite_df, out_dir, db=False, mask=None, mask_prefix="", mask_suffix="", title="", figsize=(8.5, 12)):

  import matplotlib
  matplotlib.use('Agg')

  import numpy
  from matplotlib import pyplot as plt

  from datetick import datetick

  plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman No9 L', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'legend.fontsize': 6,
  })
  legend_prop = {'family': 'monospace', 'size': 6}

  if mask is not None:
    b_dict, satellite_df = apply_mask(b_dict, satellite_df, mask)

  # Use a local copy so plotting helpers cannot mutate b_dict['times'] in place.
  t = list(b_dict['times'])
  p = b_dict['positions']
  r = (p[:, 0] ** 2 + p[:, 1] ** 2 + p[:, 2] ** 2) ** 0.5
  rho = (p[:, 0] ** 2 + p[:, 1] ** 2) ** 0.5
  lat = numpy.arctan2(p[:, 2], numpy.sqrt(rho)) * 180 / numpy.pi
  lon = numpy.arctan2(p[:, 1], p[:, 0]) * 180 / numpy.pi

  if db:
    y1 = b_dict['db_meas']
    y2 = b_dict['db_models']
    ylabels = ['$\\Delta B_x$ (nT)', '$\\Delta B_y$ (nT)', '$\\Delta B_z$ (nT)']
  else:
    y1 = b_dict['b_meas']
    y2 = b_dict['b_models']
    ylabels = ['$B_x$ (nT)', '$B_y$ (nT)', '$B_z$ (nT)']

  n_stack = 2 + y1.shape[1]

  fig_t = plt.figure(figsize=figsize)
  gs_t = fig_t.add_gridspec(n_stack, hspace=0.05)
  axs_t = gs_t.subplots(sharex=True)

  fig_s = plt.figure(figsize=(8.5, 8.5))
  gs_s = fig_s.add_gridspec(y1.shape[1])
  axs_s = gs_s.subplots(sharex=False)

  for i in range(n_stack):
    if i == 0:
      axs_t[i].set_title(title)
      r_g = 42164 / R_E
      tc, rc = utilrsw.mpl.insert_nans(t, r)
      if title.startswith("GOES"):
        axs_t[i].plot(tc, rc - r_g, 'k')
        axs_t[i].set_ylabel('r - R$_{\\mathrm{G}}$ (R$_{\\mathrm{E}}$)')
      else:
        axs_t[i].plot(tc, rc, 'k')
        axs_t[i].set_ylabel('r (R$_{\\mathrm{E}}$)')
      axs_t[i].grid(True)
      continue

    if i == 1:
      tlat, latc = utilrsw.mpl.insert_nans(t, lat)
      tlon, lonc = utilrsw.mpl.insert_nans(t, lon)
      tlon, lonc = utilrsw.mpl.insert_nans(t, lon, y_thresh=180)

      axs_t[i].plot(tlon, lonc, 'b')
      axs_t[i].plot(tlat, latc, 'k')
      axs_t[i].legend(['Longitude', 'Latitude'], prop=legend_prop)
      axs_t[i].set_ylabel('degrees')
      axs_t[i].set_yticks(numpy.arange(-180, 180 + 90, 90))
      axs_t[i].grid(True)
      continue

    c = i - 2
    tc, yc = utilrsw.mpl.insert_nans(t, y1[:, c])
    axs_t[i].plot(tc, yc, 'k', label='measured')
    axs_t[i].set_ylabel(ylabels[c])
    axs_t[i].grid(True)

    axs_s[c].set_ylabel(f'{ylabels[c]} predicted')
    if c == y1.shape[1] - 1:
      axs_s[c].set_xlabel('measured')
    axs_s[c].grid(True)

    for model in y2.keys():
      label = model
      if model == '0':
        label = 'IGRF'
      if db:
        stats = b_dict['db_metrics'][model]
      else:
        stats = b_dict['b_metrics'][model]
      label = model_name_short(label)
      fn = stats['n_nan'][c] / len(t)
      pe = f"{stats['pe'][c]:5.2f}" if not numpy.isnan(stats['pe'][c]) else "     "
      label = f"{label} PE={pe}"
      if fn > 0:
        label += f" $f_n$={fn:.2f}"
      tc, yc = utilrsw.mpl.insert_nans(t, y2[model][:, c])
      axs_t[i].plot(tc, yc, label=label)
      axs_t[i].legend(prop=legend_prop)
      axs_s[c].plot(y1[:, c], y2[model][:, c], '.', ms=2, label=label)
      axs_s[c].legend(loc='center left', bbox_to_anchor=(1.02, 0.5), handletextpad=0.0, prop=legend_prop)

  for ax in axs_s:
    ax.set_aspect('equal', adjustable='box')
    ax.set_box_aspect(1)

  fig_t.align_ylabels(axs_t)
  datetick(axes=axs_t[-1])

  b_str = "_db" if db else "_b"
  savefig(fig_t, os.path.join(out_dir, f"{mask_prefix}timeseries{b_str}{mask_suffix}.png"))
  savefig(fig_s, os.path.join(out_dir, f"{mask_prefix}scatter{b_str}{mask_suffix}.png"))


def savefig(fig, file):
  from matplotlib import pyplot as plt

  print(f"  Writing {file}")
  if not os.path.isdir(os.path.dirname(file)):
    os.makedirs(os.path.dirname(file), exist_ok=True)
  fig.savefig(file, dpi=300, bbox_inches='tight')
  plt.close(fig)