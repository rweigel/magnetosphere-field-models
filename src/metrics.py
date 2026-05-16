def metrics(b_meas, b_models):
  import numpy

  stats = {}
  for model in b_models.keys():

    mean_error = numpy.full(b_meas.shape[1], numpy.nan)
    mean_abs_error = numpy.full(b_meas.shape[1], numpy.nan)
    rmse = numpy.full(b_meas.shape[1], numpy.nan)
    pe = numpy.full(b_meas.shape[1], numpy.nan)
    cc = numpy.full(b_meas.shape[1], numpy.nan)

    for c in range(b_meas.shape[1]):
      n_nan = numpy.sum(numpy.isnan(b_models[model][:, c]))
      if n_nan == b_meas.shape[0]:
        msg = f"    Warning: Model '{model}' has all NaN values ({n_nan}) "
        msg += f"for component {c}. Metrics will be NaN for this component."
        print(msg)
        continue

      # Catch case where b_meas[c] - b_models[model][c] is empty
      if numpy.isnan(b_meas[:, c] - b_models[model][:, c]).all():
        msg = f"    Warning: difference between measured and model = '{model}' "
        msg += f"is all NaN for component {c}. Metrics will be NaN for this component."
        print(msg)
        continue

      mean_error[c] = numpy.nanmean(b_meas[:, c] - b_models[model][:, c])
      mean_abs_error[c] = numpy.nanmean(numpy.abs(b_meas[:, c] - b_models[model][:, c]))
      rmse[c] = numpy.sqrt(numpy.nanmean((b_meas[:, c] - b_models[model][:, c])**2))

      num = numpy.nanmean((b_meas[:, c] - b_models[model][:, c])**2)
      den = numpy.nanvar(b_meas[:, c])
      if den == 0:
        msg = f"    Warning: Measured values have zero variance for component {c}."
        msg += "PE will be NaN for this component."
        print(msg)
      else:
        pe[c] = 1 - num/den

      A = b_meas[:, c] - numpy.nanmean(b_meas[:, c])
      B = b_models[model][:, c] - numpy.nanmean(b_models[model][:, c])
      C = numpy.nanstd(b_meas[:, c])
      D = numpy.nanstd(b_models[model][:, c])
      if C == 0 or D == 0:
        if model != '0':
          # When comparing db for model to measurements, db for '0' (IGRF) is zero.
          # So we expect the std to be zero and don't need to warn.
          msg = f"    Warning: Model '{model}' has zero standard deviation for "
          msg += f"component {c}. CC will be NaN for this component."
          print(msg)
      else:
        cc[c] = numpy.nanmean(A * B, axis=0) / (C * D)

    stats[model] = {
      'n_nan': numpy.sum(numpy.isnan(b_models[model]), axis=0),
      'mean_error': mean_error,
      'mean_abs_error': mean_abs_error,
      'rmse': rmse,
      'pe': pe,
      'cc': cc
    }

  return stats