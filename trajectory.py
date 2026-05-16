import os
import sys

import pandas

import utilrsw
import spacepy_field

from src.cli import cli
from src.constants import R_E
from src.metrics import metrics
from src.plot import plots
from src.table import table
from src.util import satellite_id2name, subset_extMags


def compute_field(satellite_df, extMags, n_max, satellite_name):
  import numpy
  import pandas

  import gc
  gc.set_threshold(10000, 10, 10)

  # Table 1 in documentation,
  # {pkl_dir}/../doc/Magnetic Field Modeling Database Description Final.pdf,
  # indicates that position and field in GSM.

  if n_max > 0:
    satellite_df = satellite_df.iloc[:n_max]

  positions = (satellite_df[['x[km]', 'y[km]', 'z[km]']].values / R_E).tolist()

  ymdhms = satellite_df[['year', 'month', 'day', 'hour', 'minute', 'second']]
  times = pandas.to_datetime(ymdhms).dt.to_pydatetime().tolist()

  if '0' not in extMags:
    print("  Adding required '0' (IGRF) to extMags.")
    # Need IGRF to get total field; only non-IRGF field included in input files.
    extMags = ['0'] + extMags

  b_models = {}
  for extMag in extMags:

    if extMag == '0':
      print(f"  Calculating '{extMag}' (IGRF)")
    else:
      print(f"  Calculating IGRF + {extMag}")

    kwargs = {
      "progress": True,
      "progress_prefix": f"{satellite_name}/{extMag} ",
      "grid": False,
      "csys": 'GSM',
      "intMag": 0
    }
    b_models[extMag] = spacepy_field.field(times, positions, extMag, **kwargs)


  b_dict = {
    'times': times,
    'positions': numpy.array(positions),
    'b_models': b_models
  }

  return b_dict


def add_nn_field(satellite_id, b_dict, nn_id):

  run_id = nn_id.split(":")[0]
  model_id = nn_id.split(":")[1]

  nn_dir = f"../timeseries-predict/data/results/satellite-b/{run_id}/{satellite_id}/lno/lno.pkl"
  print(f"    Reading {nn_dir}")
  with open(nn_dir, 'rb') as f:
    import pickle
    reps = pickle.load(f)

  start = b_dict['times'][0]
  stop = b_dict['times'][-1]

  measured_train = reps[0]['data']['train']
  measured_test = reps[0]['data']['test']
  predicted_train = reps[0]['models'][model_id]['predicted']['train']
  predicted_test = reps[0]['models'][model_id]['predicted']['test']

  # Combine predicted_train and predicted_test into a single DataFrame with a 'datetime' column.
  # Sort by 'datetime' and then filter to the specified time range.
  predicted = pandas.concat([predicted_train, predicted_test], ignore_index=True)
  predicted = predicted.sort_values('datetime')
  predicted = predicted[(predicted['datetime'] >= start) & (predicted['datetime'] <= stop)]

  measured = pandas.concat([measured_train, measured_test], ignore_index=True)
  measured = measured.sort_values('datetime')
  measured = measured[(measured['datetime'] >= start) & (measured['datetime'] <= stop)]
  measured = measured[['datetime', 'bx[nT]', 'by[nT]', 'bz[nT]']]

  nn_times = pandas.to_datetime(predicted['datetime']).to_numpy()
  b_times = pandas.to_datetime(b_dict['times']).to_numpy()
  if len(nn_times) != len(b_times) or not (nn_times == b_times).all():
    # TODO: Make times the union of b_dict['times'] and predicted['datetime'],
    # and align b_dict['b_meas'] and b_dict['b_models'] with the new times,
    # filling in NaN for any time points that are in one but not the other.
    # Print out differences in times for debugging.
    nn_only_times = set(nn_times) - set(b_times)
    b_only_times = set(b_times) - set(nn_times)
    print(f"NN times not in b_dict['times']: {sorted(nn_only_times)}")
    print(f"b_dict['times'] not in NN times: {sorted(b_only_times)}")
    raise ValueError(f"{satellite_id} NN datetime values do not match b_dict['times']")

  db_model = predicted[['bx[nT]', 'by[nT]', 'bz[nT]']].to_numpy()
  b_dict['db_models'][nn_id] = db_model


def run_one(pkl, pkl_dir, out_dir, n_max, recalc_field, nn_run_ids, extMags):

  satellite_id = pkl.split("_")[0]
  satellite_id_year = satellite_id + "_" + pkl.split("_")[1]
  satellite_name = satellite_id2name(satellite_id)

  print(f"Processing {satellite_id} ({satellite_id_year})")

  in_file, out_file = _io_files(pkl_dir, out_dir, pkl, n_max)
  if not os.path.exists(in_file):
    raise FileNotFoundError(f"Pickle file {in_file}")

  print(f"  Reading db measured from {in_file}")
  satellite_df = pandas.read_pickle(in_file)
  if n_max > 0:
    satellite_df = satellite_df.iloc[:n_max]

  b_dict = None
  extMags_needed = extMags
  if not recalc_field:
    if os.path.exists(out_file):
      print(f"  Calculation file exists. Reading {out_file}")
      b_dict = pandas.read_pickle(out_file)
      extMags_needed = subset_extMags(extMags, b_dict['b_models'].keys())

  if len(extMags_needed) != 0:
    computed_b_dict = compute_field(satellite_df, extMags_needed, n_max, satellite_id_year)
    if b_dict is None:
      b_dict = computed_b_dict
    else:
      b_dict['b_models'].update(computed_b_dict['b_models'])

  if b_dict is None:
    raise RuntimeError("No field models were loaded or computed.")

  # At this point, b_dict has keys 'times', 'positions', and 'b_models'
  # (with all requested extMag models). The source for the measurements
  # (Stephens database) only provides db_meas. Compute db for all extMag models.
  b_dict['db_models'] = {}
  for model in b_dict['b_models'].keys():
    b_dict['db_models'][model] = b_dict['b_models'][model] - b_dict['b_models']['0']

  b_dict['db_meas'] = satellite_df[['bx[nT]', 'by[nT]', 'bz[nT]']].values

  # Add IGRF field to get total field for comparison with measurement.
  # TODO: We don't know if this is the same 'IGRF' field subtracted from
  #       the measurements to get db_meas. This need to be checked.
  b_dict['b_meas'] = b_dict['db_meas'] + b_dict['b_models']['0']

  if 'nn_mimo' in b_dict['db_models']:
    del b_dict['db_models']['nn_mimo'] # Old model name.
  if 'nn_mimo' in b_dict['b_models']:
    del b_dict['b_models']['nn_mimo'] # Old model name.

  # Add db_models[run_id] to b_dict. The NN model predicts db measured from
  # the Stephens database.
  if nn_run_ids is not None and len(nn_run_ids) > 0:
    print("  Reading db predicted NN results.")
    for nn_run_id in nn_run_ids:
      print(f"    Adding NN results for run_id '{nn_run_id}'")
      add_nn_field(satellite_id, b_dict, nn_run_id)
      # Add IGRF field to NN model to get total field for comparison with measurement.
      b_dict['b_models'][nn_run_id] = b_dict['db_models'][nn_run_id] + b_dict['b_models']['0']

  print("  Calculating metrics.")
  b_dict['b_metrics'] = metrics(b_dict['b_meas'], b_dict['b_models'])
  b_dict['db_metrics'] = metrics(b_dict['db_meas'], b_dict['db_models'])

  print(f"  Writing {out_file}")
  pandas.to_pickle(b_dict, out_file)

  table(b_dict, satellite_id_year, os.path.dirname(out_file))
  plots(b_dict, satellite_df, os.path.dirname(out_file), title=satellite_name)


def combine(in_dir, out_dir, satellite):
  import numpy

  dir_names = os.listdir(out_dir)
  prefixes = set(d.split("_")[0] for d in dir_names)
  for prefix in prefixes:
    if satellite and prefix != satellite:
      continue

    print(f"Combining model results for satellite '{prefix}'")
    satellite_dirs = [
      d for d in dir_names
      if d.startswith(prefix + "_") and os.path.isdir(os.path.join(out_dir, d))
    ]
    satellite_dirs.sort()

    combined_b_dict = None

    for satellite_dir in satellite_dirs:
      b_dict_path = os.path.join(out_dir, satellite_dir, "calcs.pkl")
      if not os.path.exists(b_dict_path):
        print(f"  Warning: {b_dict_path} does not exist. Skipping.")
        continue
      print(f"  Reading {b_dict_path}")
      b_dict = pandas.read_pickle(b_dict_path)
      if combined_b_dict is None:
        combined_b_dict = b_dict

      else:

        combined_b_dict['times'] = combined_b_dict['times'] + b_dict['times']
        combined_b_dict['positions'] = numpy.concatenate([combined_b_dict['positions'], b_dict['positions']], axis=0)

        for key in ['b_models', 'db_models']:
          for model in b_dict[key].keys():
            if model not in combined_b_dict[key]:
              combined_b_dict[key][model] = b_dict[key][model]
            else:
              combined_b_dict[key][model] = numpy.concatenate([combined_b_dict[key][model], b_dict[key][model]], axis=0)

        for key in ['b_meas', 'db_meas']:
          combined_b_dict[key] = numpy.concatenate([combined_b_dict[key], b_dict[key]], axis=0)

    pkl_path = os.path.join(out_dir, prefix, "output.pkl")
    utilrsw.mkdir(os.path.dirname(pkl_path))
    print(f"  Writing combined b_dict for satellite '{prefix}' to {pkl_path}")
    pandas.to_pickle(combined_b_dict, pkl_path)

    # Combine all satellite_dfs into one DataFrame and write to combined_satellite_df.pkl.
    print(f"Combining satellite dataframes for '{prefix}'")
    files = os.listdir(in_dir)
    satellite_files = [
      f for f in files
      if f.startswith(prefix + "_") and f.endswith(".pkl")
    ]
    satellite_files.sort()
    prefixes = set(d.split("_")[0] for d in dir_names)

    combined_satellite_df = None
    for satellite_file in satellite_files:
      if satellite and prefix != satellite:
        continue
      print(f"  Reading {satellite_file}")
      satellite_df = pandas.read_pickle(os.path.join(in_dir, satellite_file))
      if combined_satellite_df is None:
        combined_satellite_df = satellite_df
      else:
        combined_satellite_df = pandas.concat([combined_satellite_df, satellite_df], ignore_index=True)

      pkl_path = os.path.join(out_dir, prefix, "input.pkl")
      utilrsw.mkdir(os.path.dirname(pkl_path))
      print(f"  Writing combined satellite dataframe for '{prefix}' to {pkl_path}")
      combined_satellite_df.to_pickle(pkl_path)

  return combined_b_dict, combined_satellite_df


def _io_files(pkl_dir, out_dir, pkl, n_max):
  in_file = os.path.join(pkl_dir, pkl)

  basename = os.path.splitext(os.path.basename(pkl))[0]
  n_max_str = f"n_max-{n_max}" if n_max > 0 else ""
  if n_max_str:
    n_max_str = f"/{n_max_str}"

  out_file = os.path.join(out_dir, f"{basename}{n_max_str}/calcs.pkl")
  if not os.path.isdir(os.path.dirname(out_file)):
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

  return in_file, out_file


def _satellite_pkls(pkl_dir, satellite):
  files = os.listdir(pkl_dir)
  pkls = [f for f in files if f.endswith(".pkl") and f.startswith(satellite)]
  if satellite:
    [pkl for pkl in pkls if pkl.startswith(satellite)]
  pkls.sort()
  return pkls


def main():
  args = cli()
  #b_dict, satellite_df = combine(args.pkl_dir, args.out_dir, args.satellite)
  #breakpoint()
  pkls = _satellite_pkls(args.pkl_dir, args.satellite)

  run_args = (
    args.pkl_dir,
    args.out_dir,
    args.n_max,
    args.recalc_field,
    args.nn_run_ids,
    args.extMags
  )
  jobs = [(pkl, *run_args) for pkl in pkls]

  if args.workers <= 1 or len(pkls) <= 1:
    utilrsw.run_serial(run_one, jobs)
  else:
    utilrsw.run_parallel(run_one, jobs, max_workers=args.workers)


if __name__ == '__main__':
  try:
    main()
  except KeyboardInterrupt:
    print("\nInterrupted by user (Ctrl+C). Exiting.", file=sys.stderr)

