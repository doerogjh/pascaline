# Troubleshooting

`pascaline doctor` tests the CPU's and the GPU's kernels for about a minute and prints a report in Markdown, without paths or names, that can be pasted into an issue.

| message | what to do |
|---|---|
| the driver is missing, or sees no GPU | install NVIDIA's driver, version 525 to 580, on Windows 528.33 to 580 |
| the driver was updated while the PC was running | restart |
| no Pascal GPU | the kernels are built for compute capability 6.1 only |
| the model needs … MiB of RAM next to VRAM | close programs, use a smaller `--ctx`, or a smaller file |
| port 8080: address already in use | `--port N`, or stop the other program |
| no model has this in its name | `pascaline models` lists what was found; add `models = DIR` to the settings |

## Slow answers

- The first answers after loading are slower for models with experts in RAM: the engine is still learning which experts belong into VRAM.
- `pascaline serve --web`, page *Monitoring*, shows whether the GPU, the CPU or a disk is the limit.
- Programs that compute on the CPU at the same time slow the experts in RAM.
- Qwen4 reads its n-gram table while it writes. The file belongs on an SSD.

## Cards that misread their memory

Some old cards return wrong bits when their memory runs at the factory clock. The signs are answers that turn into nonsense, or lines with `NVRM: Xid` in the kernel log.
`pascaline doctor` repeats one product for eight seconds and tells whether a result ever changes. A short test can find a bad card, but it cannot prove a good one.

Such a card can often be used at a lower memory clock. How much lower differs from card to card. On Linux, for example:

```bash
sudo lab/gpu-clocks.py 0 -1000
```

The script only ever lowers clocks, and a restart restores the factory values. So that the step cannot be forgotten, the settings can refuse to run without it:

```
max_memory_offset = -1000
memory_offset_command = sudo lab/gpu-clocks.py 0 -1000
```

Healthy cards need none of this, and without the setting the program never looks at the clock.

## Why the kernels copy to shared memory first

For work on the kernels: ordinary global loads are not cached on these cards. Marking them as cached (`__ldg`) makes some kernels faster, but it also
stresses a card with weak memory more, so the kernels do without it: they read each tile once and share it inside the block.
