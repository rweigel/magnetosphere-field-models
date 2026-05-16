import os


def cli():
  import argparse

  import utilrsw

  def parse_csv(value):
    return [part.strip() for part in value.split(',') if part.strip()]

  description = "Compute and plot magnetic field models for satellite data."
  parser = argparse.ArgumentParser(description=description)
  parser.add_argument(
    "--recalc-field",
    dest="recalc_field",
    action="store_true",
    help="If set, recomputes SpacePy/IRBEM model fields even if .calcs.pkl file already exists."
  )
  parser.add_argument(
    "--n-max",
    dest="n_max",
    type=int,
    default=-1,
    help="Number of data points to compute. If not set, computes for all data points."
  )
  parser.add_argument(
    "--satellite",
    dest="satellite",
    type=str,
    default="",
    help="If set, only processes files that start with this string (e.g., 'goes' to process all goes satellites or 'goes8' or 'goes8_1996')."
  )
  parser.add_argument(
    "--pkl-dir",
    dest="pkl_dir",
    type=str,
    default="../timeseries-predict/data/raw/satellite-b/files/",
    help="Directory containing input .pkl files and where output .calcs.pkl files will be written."
  )
  parser.add_argument(
    "--out-dir",
    dest="out_dir",
    type=str,
    default=os.path.join(utilrsw.script_dir(relative=True), "..", "data"),
    help="Output director for results."
  )
  parser.add_argument(
    "--ext-mags",
    dest="extMags",
    type=parse_csv,
    default=['0', 'MEAD', 'T87SHORT', 'T87LONG', 'T89', 'T96', 'OPQUIET', 'OPDYN', 'OSTA'],
    help="Comma-separated list of external magnetic field models to compute."
  )
  parser.add_argument(
    "--nn-run-ids",
    dest="nn_run_ids",
    type=parse_csv,
    default=None,
    help="Comma-separated list of neural network run IDs to compute (e.g., 'run-0:nn_miso')."
  )
  parser.add_argument(
    "--workers",
    dest="workers",
    type=int,
    default=max(1, (os.cpu_count() or 1) // 2),
    help="Number of files to process in parallel. Use 1 to disable parallelism."
  )
  args = parser.parse_args()

  return args
