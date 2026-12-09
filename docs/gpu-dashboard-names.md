# GPU names on the dashboard

Both server backends expose the same identity fields alongside per-GPU telemetry.
QEngine uses the NVML device name, PCI subsystem vendor and full PCI hardware
ID (vendor:device:subvendor:subdevice), board part number when supported, and an
offline PCI ID snapshot. The title prefers a locally configured name, then a
recognized exact manufacturer part number, then an informative matching PCI
subsystem label, then the vendor plus driver name. Each title has a source.
The database may label a system, rather than a retail graphics card, and some
boards share subsystem IDs. The exact retail variant cannot always be determined
from software. No internet calls occur during identification.

The two explicitly supported Gigabyte part-number strings are documented on the
manufacturer pages:
- https://www.gigabyte.com/Graphics-Card/GV-N5070AORUS-M-12GD
- https://www.gigabyte.com/Graphics-Card/GV-N507TAORUS-M-16GD

The matching manufacturer model is shown only if the driver reports the part
number, matching vendor and matching GPU family. A generic part number or an
unlisted subsystem falls back to e.g. Gigabyte GeForce RTX 5070, not MASTER.

## Optional exact names

If the driver cannot identify the precise variant, create
`server/gpu_names.local.json` or set `QENGINE_GPU_NAMES_FILE` to an absolute
path to a JSON file. Copy the PCI hardware ID from the GPU card and specify the
verified retail name. For example (illustrative IDs, not actual AORUS IDs):

```json
{
  "10de:2f04:1458:1234": "Gigabyte AORUS GeForce RTX 5070 MASTER 12G",
  "00000000:05:00.0/10de:2c05:1458:5678": "Gigabyte AORUS GeForce RTX 5070 Ti MASTER 16G"
}
```

The optional bus prefix distinguishes identical hardware IDs at different
locations. A bus-qualified match takes precedence. Restart the server to reload
the local names. The default local file is ignored by Git.

PCI lookup data source and license: `server/gpu_pci_ids.LICENSE`.
