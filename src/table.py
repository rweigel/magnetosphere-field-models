import os

import pandas


def table(b_dict, satellite_name, out_dir):
  markdown = ""

  files = {
    'b_metrics': ['timeseries_b.png', 'scatter_b.png'],
    'db_metrics': ['timeseries_db.png', 'scatter_db.png']
  }
  # Convert to link strings for markdown.
  for key in files.keys():
    files[key] = [f"![{filename}]({filename})" for filename in files[key]]
    files[key] = "\n".join(files[key])

  for key in ['b_metrics', 'db_metrics']:
    rows = []
    for model, metrics in b_dict[key].items():
      row = {
        'model': model,
        'PEx': metrics['pe'][0],
        'PEy': metrics['pe'][1],
        'PEz': metrics['pe'][2],
        'CCx': metrics['cc'][0],
        'CCy': metrics['cc'][1],
        'CCz': metrics['cc'][2],
        'RSMEx': metrics['rmse'][0],
        'RSMEy': metrics['rmse'][1],
        'RSMEz': metrics['rmse'][2],
        'MEx': metrics['mean_error'][0],
        'MEy': metrics['mean_error'][1],
        'MEz': metrics['mean_error'][2]
      }
      rows.append(row)

    df = pandas.DataFrame(rows)

    # Sort rows based on sum of PEx + PEy + PEz
    df['_pe_sum'] = df[['PEx', 'PEy', 'PEz']].sum(axis=1, min_count=1)
    df = df.sort_values('_pe_sum', ascending=False, na_position='last').drop(columns=['_pe_sum'])

    markdown += f"## {satellite_name} - {'B' if key == 'b_metrics' else 'ΔB'} Metrics\n\n"
    markdown += df.to_markdown(index=False, floatfmt=".2f") + "\n\n"
    markdown += f"{files[key]}\n\n[Plots by day](figures)\n\n"

  out_file = os.path.join(out_dir, "summary.md")
  print(f"  Writing {out_file}")

  with open(out_file, "w", encoding="utf-8") as file:
    file.write(markdown)
