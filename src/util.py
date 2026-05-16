import spacepy_field


def subset_extMags(requested, computed):

  # Remove any model that is not a SpacePy/IRBEM model.
  spacepy_models = spacepy_field.external_models()
  computed = [m for m in computed if m in spacepy_models]

  # Find models in _requested that are not in _computed.
  needed = [model for model in requested if model not in computed]

  print(f"    Models computed:   {computed}")
  print(f"    Models requested:  {requested}")
  print(f"    Models to compute: {needed}")

  return needed


def model_name_short(model, max_len=8):
  if model.startswith("run"):
    # Shorten run-0 to r0, run-1 to r1, etc.
    model = "r" + model.split("-")[1]
    model = model.replace("nn_", "")
  return model[0:max_len] if len(model) > max_len else model + " " * (max_len - len(model))


def satellite_id2name(satellite):
  s = str(satellite).strip()
  if not s:
    return s

  satellite_map = {
    'goes8': 'GOES-8',
    'goes9': 'GOES-9',
    'goes10': 'GOES-10',
    'goes11': 'GOES-11',
    'goes12': 'GOES-12',
    'goes13': 'GOES-13',
    'goes14': 'GOES-14',
    'goes15': 'GOES-15',
    'rbspa': 'RBSP-A',
    'rbspb': 'RBSP-B',
    'themisa': 'THEMIS-A',
    'themisb': 'THEMIS-B',
    'themisc': 'THEMIS-C',
    'themisd': 'THEMIS-D',
    'themise': 'THEMIS-E',
    'polar': 'Polar',
    'imp8': 'IMP-8',
    'geotail': 'Geotail',
    'cluster1': 'Cluster-1',
    'cluster2': 'Cluster-2',
    'cluster3': 'Cluster-3',
    'cluster4': 'Cluster-4'
  }

  return satellite_map.get(satellite, satellite)
