# magneto

<p align="center">
  <img src="docs/assets/benchmarks.png" alt="magneto Prefill and Decode Benchmarks on AMD Radeon AI PRO R9700 (gfx1201)" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP multi-architecture inference engine targeting 1× and 2× AMD Radeon AI PRO R9700 (<code>gfx1201</code>, RDNA 4, 32 GiB GDDR6, PCIe Gen5 P2P).</strong>
</p>

Zero Python, zero PyTorch, zero garbage collection, and zero RCCL in the serving hot path — engineered natively for discrete GDDR6 VRAM with unified runtime abstractions (`IModelGraph`, `IStatePool`, `ISpecDrafter`, `ITokenizer`), wave32 SIMT & RDNA 4 BF16/FP8/FP16/INT8 WMMA kernels (**`4,832/4,832`** unique compiled `gfx1201` kernels with zero register spills across `/workspace/build`), `hipBLASLt`, paired single-device Dual-GPU `HipGraph`s synchronized via 2 µs `SCOPE_SYSTEM` P2P flags, Linux `epoll` + `eventfd` OpenAI HTTP/SSE streaming, and `O_DIRECT` NVMe prefix caching.

---

## Benchmarks (1× & 2× AMD Radeon AI PRO R9700 · `gfx1201` · ROCm 10.2)

### `Qwen/Qwen4-35B-A3B` (Native & Official `localeval` HTTP · `FP8`, FITQ `5.00bpw`, & EXL3 `4.36bpw v3`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 1K / 4K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`EXL3 4.36bpw` (8B native)** | `2× TP=2`, `off / mtp / df` | **`99.2`** `off` · `137.6 / 141.1` `mtp` · `149.3 / 150.3` `df` | **`299.9 / 648.1`** *(mtp `c=4 372.9`, same `676.3`, `16K 520.0`)* | `6,169 / `**`6,748 / 6,196`** *(32K `5,850`)* | KL21 `0.0232` (`0/14`) · `T=0` `24/24` |
| **`EXL3 4.36bpw` (8B HTTP)** | `2× TP=2`, `dflash / mtp` | `df:` **`130.7 / 120.6 / 129.2`** · `mtp:` **`136.8 / 121.3 / 134.3`** | `mtp:` **`221.1 / 373.1`** (`df 212.3 / 373.1`) | `mtp:` `5,953 / `**`6,552 / 5,479`** *(`12,243` marg)* | **GSM8K `0.960` (`188.6` df / `161.1` mtp)** · `0` faults |
| **`EXL3 4.36bpw` (8B native)** | `1×`, `off / mtp / df` | **`87.3`** `off` · `118.0 / 129.0` `mtp` · `148.6 / 150.0` `df` | **`250.1 / 509.9`** *(`530.2` same, `code 207.2b`, `edit 254.4b`)* | `4,315 / `**`4,777 / 4,315`** *(32K `4,078`)* | **KL21 `0.0172` (`97.30%`, `0/14`)** · `T=0` `24/24` |
| **`EXL3 4.36bpw` (8B HTTP)** | `1×`, `dflash / mtp` | `df:` **`135.0 / 96.3 / 100.2`** · `mtp:` **`111.1 / 129.3 / 104.9`** | **`179.7 / 281.9`** *(df `176.5 / 280.5`)* | `4,353 / `**`4,615 / 3,930`** | **GSM8K `0.960` (`165.7` df / `137.1` mtp)** · `0` faults |
| **`EXL3 4.36bpw` (8B HTTP)** | `2× DP=2`, `dflash` (`k=15`) | **`110.5 / 104.3 / 109.3`** | **`220.3 / 474.5`** | `4,164 / 4,471 / 3,970` | **GSM8K `0.960` @ `168.7 tok/s`** · `0` faults |
| **`FP8` (7B+MTP-1207 native)** | `2× TP=2`, `off / mtp` | **`115.8`** `off` · `143.6 / 129.6 / `**`158.5`** `mtp` | `293.2 / `**`758.9`** *(mtp `c=4 354.4`)* | `8,183 / `**`9,732 / 8,379`** | KL21 `0.0138` (`0/14`) · `T=0` `24/24` |
| **`FP8` (`localeval` MTP-1207)** | `2× TP=2`, `spec=mtp` (`k=3`) | **`134.7 / 126.0 / 145.1`** *(16K `120.8`)* | `239.6 / 469.4` | `7,837 / 8,507 / `**`7,419`** | **GSM8K `0.960` @ `167.8 tok/s`** · `0` faults |
| **`EXL3-INT8 3.2bpw MoE` (P29)** | `2× TP=2`, `off / df t6` | **`156.5`** `off` (`128`, `1K 150.4`) · **`528.7`** `lru` (`381.4s / 501.6b` code / `381.9s` edit) | **`505.1 c=4 / 1,072.2 c=16`** *(off)* | **`9,227 / 11,859 / 12,363 / 11,685`** *(1K / 4K / 8K / 16K)* | **KL21 `0.0388` (`0/14`)** · **`GSM8K 0.960`** · `T=0 9/9` · **BB `401.8 / 400.2`** peak (`380.1` final, `14.4ms p99`, `64ms TTFT`) · **`15.95 GB`** |
| **`EXL3-INT8 3.2bpw MoE` (P29)** | `1×`, `off / df t6` | **`144.5`** `off` (`128`, `1K 139.4`) · `429.3` `lru` (`212.5s` code / `315.6s` edit) | **`406.9 c=4 / 777.5 c=16`** *(off)* | **`7,515 / 8,893 / 8,854 / 8,254`** *(1K / 4K / 8K / 16K)* | **KL21 `0.0304` (`0/14`)** · **`GSM8K 0.960`** · `T=0 9/9` · **BB `333.5`** (`+15.6 vs P28`, `+29.6% vs Pl.asm`, `18.4ms p99`) · **`15.95 GB`** |
| **`EXL3-INT8 3.4bpw MoE` (P29)** | `2× TP=2`, `off / df t6` | **`155.9`** `off` (`128`) · **`517.7`** `lru` (`363.2s / 473.8b` code / `286.7s` edit) | **`501.4 c=4 / 1,061.4 c=16`** *(off)* | **`11,900 / 12,395 / 11,710`** *(4K / 8K / 16K)* | KL21 `0.0471` (`0/14`) · `T=0 100%` · `16.75 GB` |
| **`EXL3-INT8 3.4bpw MoE` (P29)** | `1×`, `off / df t6` | **`143.7`** `off` (`128`) · **`430.0`** `lru` (`332.2s / 443.5b` code / `300.4s` edit) | **`398.6 c=4 / 760.7 c=16`** *(off)* | **`8,940 / 8,872 / 8,278`** *(4K / 8K / 16K)* | `KL21 0.0369` (`0/14`, P28) · `GSM8K 0.960` (P27) · `16.75 GB` |
| **`EXL3-INT8 3.2bpw MoE` (P28)** | `2× TP=2`, `off / df t6` | **`152.2`** `off` (`128`, `1K 147.1`) · `461.2` `lru gen=256` (`287.7s` code / `321.6s` edit) | **`491.0 c=4 / 1,035.2 c=16`** *(off)* | **`9,247 / 11,930 / 12,447 / 11,747`** *(1K / 4K / 8K / 16K)* | **KL21 `0.0388` (`0/14`)** · **`GSM8K 0.960`** · `T=0` `100%` · **BB `386.9`** (`+16.2 vs P27`, `16.1ms p99`, `64ms TTFT`) · **`15.95 GB`** |
| **`EXL3-INT8 3.2bpw MoE` (P28)** | `1×`, `off / df t6` | **`144.2`** `off` (`128`, `1K 139.1`) · **`435.5`** `lru gen=256` (`244.6s` code / `283.9s` edit) | **`408.7 c=4 / 760.6 c=16`** *(off)* | **`7,696b / 8,943 / 8,888 / 8,282`** *(1K / 4K / 8K / 16K)* | **KL21 `0.0304` (`0/14`)** · **`GSM8K 0.960`** · `T=0` `100%` · **BB `317.9`** (`file_edit 426.0` `+60.7`, `+23.6% vs Pl.asm`, `18.2ms p99`) · **`15.95 GB`** |
| **`EXL3-INT8 3.4bpw MoE` (P28)** | `2× TP=2`, `off / df t6` | **`152.7`** `off` (`128`) · **`466.5`** `lru gen=256` (`346.6s` code / **`401.8s`** edit `+94.6`) | **`494.0 c=4 / 1,030.4 c=16`** *(off)* | **`11,931 / 12,419 / 11,739`** *(4K / 8K / 16K)* | KL21 `0.0471` (`0/14`) · **`GSM8K 0.960` (P27)** · `T=0` `100%` · BB `363.4` (P27, `P26 372.8`) · `16.75 GB` |
| **`EXL3-INT8 3.4bpw MoE` (P28)** | `1×`, `off / df t6` | **`143.5`** `off` (`128`) · `406.5` `lru gen=256` (`237.9s` code / **`327.9s`** edit `+45.5`) | **`403.0 c=4 / 744.4 c=16`** *(off)* | **`8,962 / 8,878 / 8,284`** *(4K / 8K / 16K)* | **KL21 `0.0369` (`0/14`)** · **`GSM8K 0.960` (P27)** · `T=0` `100%` · BB `304.8` (P27, `P26 312.9`) · `16.75 GB` |
| **`EXL3-INT8 4bpw` (P25 native)** | `2× TP=2`, `off / df t6` | **`150.5`** `off` (`128`, `1K 150.5`) · **`416.7`** `lru gen=128` (**`458.5 lru / 359.0 code / 322.1 edit` `gen=256`**) | **`484.3 c=4 / 1,043.6 c=16`** *(off)* | **`11,654 / 12,181 / 11,513`** *(4K / 8K / 16K)* | KL21 `0.0322` (`0/13`) · `T=0` `100%` · **BB `358.1`** (`13.9ms p99`, `64ms TTFT`) |
| **`EXL3-INT8 4bpw` (P25 native)** | `1×`, `off / df t6` | **`137.6`** `off` (`128`, `1K 136.8`) · **`345.9`** `lru gen=128` (**`381.0 lru / 349.0 code / 346.6 edit` `gen=256`**) | **`390.5 c=4 / 722.9 c=16`** *(off)* | **`8,846 / 8,748 / 8,156`** *(4K / 8K / 16K)* | KL21 `0.0326` (`0/13`) · `T=0` `100%` · **BB `316.0`** (`17.9ms p99`, `67ms TTFT`) |
| **`FITQ v1.0.3` (P33 + `t6`)** | `2× TP=2`, `off / df t6` | `136.3` `off` (`128`) · **`400.8`** `lru g128` (**`414.9 g256, al=5.10`** · **`code 452.8b/216.3s`** · `edit 295.2b/181.7s`) | **`410.1 c=4 / 896.1 c=16`** *(off `g64`)* | **`11,114 / 11,487 / 12,055 / 11,670`** *(2K / 4K / 8K / 16K cold)* | **KL21 `0.0233` (`0/13`, `97.30%`)** · **`GSM8K 0.960` (`24/25`, `332.7 tok/s`, `cae5f2e3`)** · **`T=0 8/8`** · **BB `312.1` (`16.8ms p99`, Stage 0 `321.9` / `bucket0 327.6`, `64ms TTFT`)** |
| **`FITQ v1.0.3` (P33 + `t6`)** | `1×`, `off / df t6` | `110.3` `off` (`128`) · **`288.3`** `lru g128` (`295.0 g256, al=4.81` · `code 273.5b` · `edit 292.4b`) | **`300.0 c=4 / 623.1 c=16`** *(off `g64`)* | **`8,532 / 8,208 / 7,895 / 7,574`** *(2K / 4K / 8K / 16K cold)* | **KL21 `0.0254` (`0/13`, `94.59%`)** · **`T=0 6/6`** · **BB `236.6` (`+11.1 vs P32`, `22.5ms p99`, `69ms TTFT`)** |
| **`FITQ 5.00bpw` (P33 + `DF6`)** | `2× TP=2`, `off / df` | `137.1` `off` (`128`) · `332.3` `lru g128` (**`393.6 g256, al=4.79`**) | `—` | `11,817 / 11,067` *(4K / 8K)* | **KL21 `0.0270` (`0/13`, `86.49%`)** |
| **`EXL3-INT8 3.2bpw MoE` (P33 check)** | `2× TP=2`, `off / df t6` | **`158.7`** `off` (`128`) · `522.8` `lru g128` (`al=5.29`) | `—` | **`11,918 / 12,640`** *(4K / 8K)* | **KL21 `0.0419` (`0/13`, `81.08%`)** · zero-regression PASS |
| **`FITQ v1.0.3` (P32 + `t6`)** | `2× TP=2`, `off / df t6` | `136.3` `off` (`128`, `1K 131.5`, `4K 127.8`, `16K 113.1`) · **`399.7`** `lru g128` (**`413.0 g256, al=5.10`** · `code 447.8b/216.4s` · `edit g256 364.7b/190.1s`) | **`410.6 c=4 / 897.8 c=16`** *(off `g64`; `1K 395.1 / 868.2`)* | **`11,145 / 11,446 / 12,049 / 11,680`** *(2K / 4K / 8K / 16K cold)* | **KL21 `0.0233` (`0/13`, `97.30%`)** · **`GSM8K 0.960` (`24/25`, `321.5 tok/s`, `bcc04ac6`)** · **`T=0 8/8`** · **BB `317.3`** (`+8.5 vs P31`, `file_edit 475.0`, `17.2ms p99`, `63ms TTFT`) |
| **`FITQ v1.0.3` (P32 + `t6`)** | `1×`, `off / df t6` | `110.4` `off` (`128`, `1K 107.6`, `4K 105.2`) · **`288.3`** `lru g128` (**`295.4 g256, al=4.81`**) | **`300.0 c=4 / 628.0 c=16`** *(off; `1K 294.1 / 595.4`)* | **`8,577 / 8,248 / 7,878 / 7,555`** *(2K / 4K / 8K / 16K cold)* | **KL21 `0.0254` (`0/13`, `94.59%`)** · **`T=0 6/6`** · **BB `225.5`** (`23.7ms p99`, `69ms TTFT`) |
| **`FITQ 5.00bpw` (P32 + `DF6`)** | `2× TP=2`, `off / df` | `137.0` `off` (`128`, `1K 132.2`) · **`339.4`** `lru (al=3.85)` | **`414.8 c=4`** *(off, `1K 408.7`)* | **`11,491 / 11,834 / 12,402`** *(2K / 4K / 8K)* | **KL21 `0.0270` (`0/13`, `86.49%`)** |
| **`EXL3-INT8 3.2bpw MoE` (P32 check)** | `2× TP=2`, `off / df t6` | `158.3` `off` (`128`, `1K 151.5`) · `527.1` `lru (al=5.29)` | **`503.8 c=4`** *(off, `1K 490.4`)* | **`11,325 / 11,913 / 12,635`** *(2K / 4K / 8K)* | **KL21 `0.0419` (`0/13`, `81.08%`)** · zero-regression PASS |
| **`FITQ v1.0.3` (P31 + `t6`)** | `2× TP=2`, `off / df t6` | **`137.2`** `off` (`128`, `1K 127.4`, `4K 121.7`, `16K 102.2`) · **`397.0`** `lru g128` (**`409.0 g256, al=5.10`** · `code 204.4b/208.4s` · **`edit 282.7b/564.6s, al=5.64`**) | **`407.5 c=4 / 884.2 c=16`** *(off; `c=4 1K 391.3`, `c=16 1K 850.8`)* | **`11,061 / 11,494 / 12,048 / 11,666`** *(2K / 4K / 8K / 16K cold)* | **KL21 `0.0233` (`0/13`, `97.30%`)** · **`GSM8K 0.960` (`24/25`, `328.8 tok/s`, `f4c3630d`)** · **`T=0 8/8`** · **BB `308.8`** (`+12.3 vs P30`, `17.2ms p99`, `64ms TTFT`) |
| **`FITQ v1.0.3` (P31 + `t6`)** | `1×`, `off / df t6` | **`110.5`** `off` (`128`, `1K 104.6`, `4K 100.9`) · **`278.4`** `lru g128` (**`284.6 g256, al=4.81`**) | **`287.2 c=4 / 619.0 c=16`** *(off; `1K 277.3 / 574.3`)* | **`8,530 / 8,222 / 7,871 / 7,553`** *(2K / 4K / 8K / 16K cold)* | **KL21 `0.0254` (`0/13`, `94.59%`)** · **`T=0 6/6`** · **BB `227.8`** (`23.2ms p99`, `68ms TTFT`) |
| **`FITQ 5.00bpw` (P31 + `DF6`)** | `2× TP=2`, `off / df` | **`137.4`** `off` (`128`, `1K 127.6`) · **`337.3`** `lru (al=3.85, +12.5)` | **`414.5 c=4`** *(off, `1K 397.5`)* | **`11,475 / 11,842 / 12,400`** *(2K / 4K / 8K)* | **KL21 `0.0270` (`0/13`, `86.49%`)** |
| **`EXL3-INT8 3.2bpw MoE` (P31 check)** | `2× TP=2`, `off / df t6` | **`158.6`** `off` (`128`, `1K 145.8`) · **`559.1`** `lru (al=5.52, +20.8)` | **`500.3 c=4`** *(off, `1K 472.2`)* | **`11,345 / 11,923 / 12,634`** *(2K / 4K / 8K)* | **KL21 `0.0419` (`0/13`, `81.08%`)** · zero-regression PASS |
| **`FITQ v1.0.3` (P30 + `t6`)** | `2× TP=2`, `off / df t6` | **`136.6`** `off` (`128`, `1K 131.3`, `4K 127.1`, `16K 112.6`) · **`385.3`** `lru g128` (**`399.3 g256, al=5.10`** · `code 200.8b/219.5s` · `edit 278.1b/404.7s`) | **`394.5 c=4 / 858.8 c=16`** *(off; `df lru c=4 573.5 / c=8 689.1`)* | **`11,058 / 11,478 / 12,050 / 11,657`** *(2K / 4K / 8K / 16K cold burst; sust `11,128 / 11,484 / 12,037 / 11,647`)* | **KL21 `0.0233` (`0/13`, `97.30%`)** · **`GSM8K 0.960` (`24/25`, `314.9 tok/s`, `f10a536c`)** · **`T=0 8/8`** · **BB `296.5`** (`17.9ms p99`, `64ms TTFT`) |
| **`FITQ v1.0.3` (P30 + `t6`)** | `1×`, `off / df t6` | **`110.3`** `off` (`128`, `1K 107.6`, `4K 105.0`) · **`268.4`** `lru g128` (**`274.1 g256, al=4.81`** · `code 181.7b/154.7s`) | **`289.7 c=4 / 574.9 c=16`** *(off; `df lru c=4 397.2`)* | **`8,528 / 8,224 / 7,887 / 7,558`** *(2K / 4K / 8K / 16K)* | **KL21 `0.0254` (`0/13`, `94.59%`)** · **`T=0 6/6`** · **BB `231.1`** (`24.7ms p99`, `69ms TTFT`) |
| **`FITQ 5.00bpw` (P30 + `DF6`)** | `2× TP=2`, `off / df` | **`137.3`** `off` (`128`, `1K 131.8`) · **`324.8`** `lru (al=3.85)` | **`397.7 c=4`** *(off, `1K 390.7`)* | **`11,417 / 11,801 / 12,328`** *(2K / 4K / 8K)* | **KL21 `0.0270` (`0/13`, `86.49%`)** |
| **`EXL3-INT8 3.2bpw MoE` (P30 check)** | `2× TP=2`, `off / df t6` | **`157.5`** `off` (`128`, `1K 150.6`) · **`538.3`** `lru (al=5.29)` | **`501.2 c=4`** *(off, `1K 484.7`)* | **`11,256 / 11,838 / 12,550`** *(2K / 4K / 8K)* | **KL21 `0.0419` (`0/13`, `81.08%`)** · zero-regression PASS |
| **`FITQ v1.0.3` (P25 + `t6`)** | `2× TP=2`, `off / df t6` | **`132.5`** `off` (`128`, **`1K 132.4`**) · **`388.8`** `lru gen=128` (**`400.9` `gen=256, al=5.10`**) | **`392.7 c=4 / 881.8 c=16`** *(off)* | **`11,301 / 11,778 / 11,167`** *(4K / 8K / 16K)* | **KL21 `0.0233` (`0/13`)** · `T=0` `100%` · **BB `298.8`** (`15.9ms p99`) |
| **`FITQ v1.0.3` (P17-W4 + `t6`)** | `1×`, `off / df Q4_0` | **`105.8`** `off` · **`255.2`** `lru` (`241.6b/198.0s` code, `248.4b/203.1s` edit) | **`383.0 c=4 / 438.1 c=8`** *(df lru; `off 576.5 c=16`)* | `8,209 / `**`7,819 / 6,843`** *(8K `7,331`)* | `T=0` `100%` (`128..4K` `b=1,4,16`) |
| **`FITQ 5.00bpw` (P17-W4 native)** | `2× TP=2`, `off / df Q4_0` | **`128.9`** `off` (`128`) · `309.2` `lru` (`358.8b/289.6s` code, `312.8b/299.9s` edit) | **`581.1 c=4 / 694.4 c=8`** *(df lru; `off 856.8 c=16`)* | **`10,885 / 10,549 / 9,430`** *(8K **`9,990`**)* | **KL21 `0.0271` (`0/14`)** · `T=0` `100%` |
| **`FITQ 5.00bpw` (P17-W4 native)** | `1×`, `off / df Q4_0` | **`107.4`** `off` (`128`) · `302.0` `lru` (`203.2s` code, `193.7b` edit) | `410.8 c=4 / `**`482.4 c=8`** *(df lru; `off 595.0 c=16`)* | `8,118 / `**`7,718 / 6,776`** *(8K **`7,252`**)* | `0` warnings · `46,833/46,833` `PRIV=0` |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `2× TP=2`, `dflash` (`k=15`) | **`179.0 / 152.4 / 129.9`** | `233.9 / `**`478.7`** | `7,206 / `**`8,337 / 6,994`** | **GSM8K `0.960` @ `208.4 tok/s`** · `0` faults |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `2× DP=2`, `dflash` (`k=15`) | **`125.5 / 115.6 / 111.0`** | **`254.2 / 498.7`** | `5,596 / 5,640 / `**`5,022`** | Shared-PLE `DP=2` (`32` slots) · `0` faults |
| **`FITQ 5.00bpw` (7B native)** | `1×`, `off / dflash` | **`101.8`** `off` · `156.1 / 139.5` `df` | **`257.0 / 581.2`** *(`668.5` same)* | `6,064 / `**`6,191 / 5,408`** | `T=0` `12/12` (`8K/32K` PF `5,811 / 5,025`) |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `1×`, `dflash` (`k=15`) | **`124.9 / 148.4 / 105.9`** | `195.1 / `**`342.3`** | `5,557 / 5,957 / 4,961` | **GSM8K `0.960` @ `170.4 tok/s`** · `0` faults |

#### Hybrid Recurrent-State Prefix Cache (`Qwen4PrefixCache` · L1 RAM + L2 `O_DIRECT` SSD @ 4096 Tokens)

| Case (`FP8 TP=2 --spec mtp`) | Cached / Prompt | Measured TTFT | Notes |
| :--- | :---: | :---: | :--- |
| **Cold Baseline** | `0 / 4,119` | `864.81 ms` | Full chunk-64 WY + BF16-WMMA prefill (`1.0×`) |
| **L1 Host-RAM LRU Hit** | `4,096 / 4,119` | **`75.99 ms`** | **`11.38×`** speedup · `COLD == RAM` 100% bitwise exact |
| **Turn-2 Post-Decode Hit** | `4,142 / 4,160` | **`72.95 ms`** | Post-deliver async-safe capture (`0.0 ms` tail) |
| **L2 `O_DIRECT` NVMe SSD Restore** | `4,096 / 4,119` | **`57.69 ms` read** (`793.59 ms` TTFT) | `155.3 MiB` (`2.82 GB/s`) · `COLD == RAM == SSD` exact |

### `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`2× TP=2` · FP8 Trunk + MXFP4 MoE + `MTP depth=3` + FP8 KV)

| Phase / Wave | Tier & Spec | Decode `c=1` (`128 / 1K / 4K / 16K`) | Batched `c=4 / c=16` (`128 / 1K`) | Prefill (`1K / 4K / 16K`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 1 Bring-Up** | `bf16+mxfp4`, `kv=bf16`, `off`, eager | `52.6 / 51.7 / 49.4 / 48.7` | `148.8 / 263.0` | `863.5 / 829.8 / 810.3` | Greedy coherent (`808` KV pages) |
| **Phase 2 Wave 1** | `fp8+mxfp4`, `kv=bf16`, `off`, paired `HipGraph` | `87.3 / 85.7 / 79.6 / 78.4` | `215.4 / 292.4` | `4,131.3 / 3,938.9 / 3,619.1` | `100.0%` HG · `-2.0 GiB/rank` (`1,456` pages) |
| **Phase 2 Wave 2** | `fp8+mxfp4`, `kv=fp8_e4m3`, `off` | `117.3 / 113.2 / 104.3 / 101.8` | `356.2 / 545.5` | `4,326.7* / 4,032.0 / 3,702.0` | `100.0%` HG · `2,876` FP8 KV pages |
| **Phase 2 Wave 3 (`off`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, `spec=off` | **`117.0 / 113.1 / 104.7 / 102.1`** | **`361.2 / 574.0`** | **`4,283.7 / 4,039.1 / 3,699.6`** | `100.0%` HG · `/metrics` contract PASS |
| **Phase 2 Wave 3 (`mtp k=3`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, **`spec=mtp k=3`** | **`234.8 / 185.7 / 198.3 / 166.2`** *(al `2.78–3.32`)* | **`410.6 / 502.9`** | **`4,283.7 / 4,039.1 / 3,699.6`** | **GSM8K `0.960` (`24/25`, `187.9 tok/s`)** · **BB `184.8 tok/s`** (`14.0ms` p50, `85ms` TTFT) · **`T=0` `100%` (`8/8`)** |
| **Phase 2 Wave 4 (`off`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, `spec=off` | **`129.2 / 124.6 / 114.3 / 109.6`** | **`382.6 / 599.8`** | **`5,008.8 / 4,989.2 / 4,559.7`** | `100.0%` HG · `4,492/4,492 PRIV=0` · `global_inv=0` |
| **Phase 2 Wave 4 (`mtp k=3`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, **`spec=mtp k=3`** | **`239.7 sust (232.4b) / 209.0 / 190.5 / 179.6`** *(al `2.88–3.25`)* | **`428.0 / 505.5`** | **`5,008.8 / 4,989.2 / 4,559.7`** | **GSM8K `0.960` (`24/25`, `191.5 tok/s`)** · **BB `187.5 tok/s`** (`13.3ms` p50, **`82.1ms` p99**, `84ms` TTFT) · **`T=0` `8/8` + `4×4096`** |
| **Phase 2 Wave 5 (`off`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, `spec=off` | **`131.3 / 130.5 / 124.1 / 120.0`** | **`386.8 / 628.6`** | **`6,810.7 / 6,521.0 / 5,787.4`** | `100.0%` HG · `4,801/4,801 PRIV=0` · `+26.9..+35.5%` PF |
| **Phase 2 Wave 5 (`mtp k=3`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, **`spec=mtp k=3`** | **`247.8 (255.4p) / 193.5 / 203.9 / 186.3`** *(HTTP `185.1 / 164.6 / 144.8 / 164.1`)* | **`430.9 / 509.6`** | **`6,810.7 / 6,521.0 / 5,787.4`** *(HTTP `5,941 / 6,094 / 5,681`)* | **GSM8K `0.960` (`24/25`, `204.2 tok/s`, `19.6s`)** · **`T=0` `8/8` (`100%`)** · `11/11` CPU · `13/13` GPU |
| **Phase 2 Wave 6 (`off`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, `spec=off` | **`132.2 / 131.0 / 124.0 / 120.2`** | **`385.9 / 633.1`** | **`7,169.3 / 6,826.8 / 6,019.7`** *(+4.0..+5.1% vs W5)* | `100.0%` HG · `4,824/4,824 PRIV=0` · 0-bit-diff vs W5/W4 |
| **Phase 2 Wave 6 (`mtp k=3`)** | `fp8+mxfp4`, `kv=fp8_e4m3`, **`spec=mtp k=3`** + Hybrid Prefix Cache | **`247.4 / 232.2 / 213.4 / 190.7`** *(HTTP `173.6 / 170.6 / 175.1 / 155.7`)* | **`446.9`** *(c=4)* | **`7,169.3 / 6,826.8 / 6,019.7`** *(srv `7,420 / 6,785 / 5,973`, HTTP `5,829 / 6,174 / 5,767`)* | **`T=0` `8/8` (`100%`)** · **3.75K Prefix Hit: `83.2ms` RAM (`6.5×`), `75.3ms` T3 (`7.2×`), `85.4ms` SSD (`6.4×`, `50.6 MB / 23.9ms`, exact)** · `unanimis 1c3fb097` |

### `Muse-Glimmer-1.5-30B-NVFP4` (`2× TP=2` · Fused NVFP4 WMMA + FlashAttention + Split-KV + `DFlash-2 k=15` + Paired `HipGraph`)

| Phase | Topology & Mode | Decode `c=1` (`128 / 1K / 4K / 16K`) | BetterBench `v26.12.2.2` | Prefill (`1K / 4K / 16K`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 2 (`localeval` HTTP)** | `2× TP=2`, `BM=16` WMMA, serial KV, `dflash k=15` | `113.7 / 38.9 / 14.4 / —` *(pk `203.4`)* | `—` | marg `534 / 297 / —` *(TTFT `1.90 / 12.20s`)* | `T=0 100%` (`1×` & `TP=2`) · `unanimis 946bea0d` |
| **Phase 3 (Native 4K)** | `2× TP=2`, Split-KV + WMMA FlashAttn + `BM=128` NVFP4 + `HipGraph` | `4K:` **`33.2 off / 61.8 df15`** *(short `35.6 / 48.9`; `1×` `20.7 / 33.8`)* | `—` | `4K (4,050t):` **`2,008 off / 1,977 df15`** | `4,832/4,832 PRIV=0` · 0-bit `R=1==R=16` · **`T=0 100%`** |
| **Phase 3 (`localeval` HTTP)** | `2× TP=2`, `dflash k=15`, `--prefill-chunk 1024`, `32K` ctx | **`172.8 / 80.5 / 52.6 / 47.4`** *(pk **`416.7`**; `4K` **`3.7×`** vs P2)* | **`91.0 tok/s`** *(file_edit `113.5`, summ `108.2`, math `105.1`, code `102.5`, TTFT `147ms`)* | **`1,826 / 1,960 / 1,936`** *(marg **`2,404 / 2,005 / 1,928`**, srv `2,110 / 2,056 / 1,975`; TTFT `0.55 / 2.09 / 8.45s`)* | **GSM8K `0.960` (`24/25`, `158.5 tok/s`)** · **`contract_check 8/8`** · `unanimis b206cf82 / d85bb65a` |

### `thinkingmachines/Inkling-2-Mini` (Zero-Regression Verified vs `v0.5.0`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 4K`) | Batched `c=4 / c=16` | Prefill (`4K / 16K`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FITQ 2.89bpw` (native 6H / 7B)** | `2× EP=2`, `spec=dflash` | `259.6 / 187.7` *(6K `371.9` pk)* | `281.7 / 844.0` *(6H `918.0`, 7B `914.0` par)* | **`8,603 / 7,904`** *(7B)* | G1 `40/40` · `T=0 9/9` · `100%` HG |
| **`FITQ 2.89bpw` (`localeval` P4C)** | `2× EP=2`, `spec=dflash` | `179.6 / 154.4` | `198.6 / 399.5` | `7,641 / 7,462` | **GSM8K `0.960` (`24/25`)** @ `275.0 tok/s` |
| **`FITQ 2.89bpw` (`localeval` P1)** | `2× DP=2`, `spec=dflash` | `169.2 / 155.9` | `242.6 / 498.6` | `6,001 / 6,139` | `DP=2` HTTP (`0.40 / 1.40 s` TTFT) |
| **`FITQ 2.89bpw` (native)** | `1×`, `spec=dflash` | `183.1 / 184.2` | `248.9 / 679.9` | `6,413 / 5,976` | `T=0 100%` (`128..16K`) · `100%` HG |
| **`FITQ 2.89bpw` (`localeval` HTTP)** | `1×`, `spec=dflash` | `189.9 / 144.4` | `176.5 / 329.0` | `6,023 / 6,124` | `v0.5.0` HTTP parity |
| **`turbo-v5.dynamo` (`localeval` HTTP)** | `1×`, `spec=dflash` | `178.8 / 145.6` | `163.6 / 279.4` | `6,261 / 6,338` | G3 `8.38e-3 (0/364)` |

<details>
<summary>Verify gates & regenerate chart</summary>

- **Compiler & ISA:** `0` warnings (`-Wall -Wextra -Werror`) across host and device builds; **`4,832/4,832`** unique compiled `gfx1201` kernels at `PRIV=0, VSP=0, SSP=0` in `magneto-bench` (`global_inv=0` on compute `.hip.o` files).
- **Tests:** **`11/11` CPU ctests (`1.33 s`)** and **`13/13` GPU ctests PASS**; **Muse-Glimmer-1.5 Phase 3 (`2× TP=2`, `DFlash-2 k=15`):** `test_muse_glimmer_kernels_gpu` ALL PASS (5/5 Phase 3 unit tests incl. 0-bit `R=1==R=16` Split-KV + `1×`/`TP=2` short & `4K` `T=0` `100%`), `contract_check 8/8`, **BetterBench `91.0 tok/s`**, `localeval speed` **`172.8 / 80.5 / 52.6 / 47.4`** decode & **`1,826 / 1,960 / 1,936`** PF (`unanimis b206cf82`), **GSM8K `0.960` (`24/25`, `158.5 tok/s`, `unanimis d85bb65a`)**; **NemoChonk Phase 2 Wave 6 (`2× TP=2`, `ZERO` env):** `T=0` `100%` (`8/8`), `0-bit-diff` W6-vs-W5 trunk & W6-vs-W4 MoE, bench PF **`7,169 / 6,827 / 6,020`** (`+4.0..+5.1%` vs W5, `8.3×` vs P1), `localeval speed` srv PF **`7,420 / 6,785 / 5,973`** / HTTP **`5,829 / 6,174 / 5,767`** (`unanimis 1c3fb097`), 3.75K Hybrid GDP+DSA Prefix Cache **`542ms -> 83.2ms` RAM (`6.5×`) / `75.3ms` T3 (`7.2×`) / `85.4ms` SSD (`6.4×`, `50.6 MB / 23.9ms`, exact)**; **Wave 5:** **GSM8K `0.960/0.960` (`24/25`, `0` errors @ `204.2 tok/s`, `unanimis aced0642`)**; **P30 `FITQ v1.0.3`:** `TP=2` `T=0 8/8`, `KL21 0.023254 (0/13, 97.30%)`, **`GSM8K 0.960` (`24/25`, `0` err @ `314.9 tok/s`, `unanimis f10a536c`)**, **BB `296.5 tok/s`** (`17.9 ms p99`, `64 ms TTFT`), cold PF **`11,058 / 11,478 / 12,050 / 11,657`**; `1×` `T=0 6/6`, `KL21 0.025423 (0/13)`, **BB `231.1 tok/s`** (`24.7 ms p99`, `69 ms TTFT`), PF **`8,528 / 8,224 / 7,887 / 7,558`**; `FITQ 5.00bpw TP=2` `KL21 0.026951 (0/13)`, PF **`12,328` @ 8K**; `EXL3-INT8 3.2bpw-moe34 TP=2` zero-reg `lru 538.3`, PF **`12,550` @ 8K**, `KL21 0.041889 (0/13)`; `nemochonk` `2× TP=2` `T=0` `100%` (`8/8` + `4×4096`), **GSM8K `0.960` (`24/25`, `0` errors @ `191.5 tok/s`, `unanimis ec0862f9`)**, **BetterBench `187.5 tok/s`** (`13.3 ms p50`, `82.1 ms p99`, `84 ms TTFT`); `qwen4-tiny` G1-Q `TP=1/2` (`1.574e-3`, `48/48`), **`35B EXL3-INT8 3.2bpw-moe34` `1× KL21 0.030381` / `TP=2 KL21 0.038819` (`0/14`, `GSM8K 0.960` on `1×` `abc0bd16` & `TP=2` `8cec88e7`, `T=0 9/9`)**, **`35B EXL3-INT8 3.4bpw-moe` `TP=2 KL21 0.047147` (`0/14`)**, **`1× KL21 0.036931` (`0/14`, P28)**, **`35B EXL3-INT8 4bpw TP=2 KL21 0.032181` (`0/13`)**, **`1× KL21 0.032620` (`0/13`)**, **`35B EXL3 1× KL21 0.035455` (`0/13`)**, `35B FP8 KL21 0.013846` (`0/14`); **`T=0` parity `100%`** & **Qwen4 BetterBench (`--quick --greedy --passes 5 --warmup 1`):** **P29 `3.2bpw-moe34 TP=2 401.8 / 400.2` peak (`14.5–14.6 ms p99`, final `380.1 tok/s`, `14.4 ms p99`, `64 ms TTFT`) / `1× 333.5 tok/s` (`+15.6` vs P28, `+29.6%` vs `Pl.asm`, `18.4 ms p99`, `68 ms TTFT`)**; P28 `TP=2 386.9` / `1× 317.9`; P27 `3.4bpw-moe TP=2 363.4` (`P26 372.8`) / `1× 304.8` (`P26 312.9`); P25 `4bpw TP=2` `358.1`, `4bpw 1×` `316.0`, `FITQ-v1.0.3 TP=2` `298.8`.
- **Regenerate chart:** `uv run tools/render_benchmarks_chart.py` (renders 2× HiDPI `2560×2160` `docs/assets/benchmarks.png`).

</details>

---

## Architecture (`core/` + `models/<arch>/`)

| Component | Path | Highlights |
| :--- | :--- | :--- |
| **Discrete-VRAM HAL & Kernels** | [`core/`](core/), [`include/magneto/`](include/magneto/) | `HipDevice`, `DeviceArena`, `PinnedPool` (`<= 512 MiB`), `pread` streaming weight uploads, `hipBLASLt`, BF16-WMMA FlashAttention + Split-K, FITQ v1.0 trellis/WMMA kernels, `dflash_ops`, PCIe Gen5 P2P slot barriers |
| **State, Cache, Tokenizer & Server** | [`core/cache/`](core/cache/), [`core/tokenizer/`](core/tokenizer/), [`core/server/`](core/server/) | `IStatePool` (paged KV + fixed per-slot recurrent/conv state snapshots), `RadixTree` + `O_DIRECT` SSD store, tiktoken + HF BPE tokenizers, `epoll`+`eventfd` HTTP/SSE & Prometheus `/metrics` |
| **`qwen4` (`Qwen/Qwen4-35B-A3B`)** | [`models/qwen4/`](models/qwen4/) | FP8 (`128×128` block scale), FITQ `5.00bpw`, & native ExLlamaV3 `4.36bpw v3` (`mul1`), host-RAM hashed `ple_embedding` (`~17.5–21.1 GiB` RSS), chunk-64 WY Gated DeltaNet WMMA prefill, Split-K/WMMA GQA + QSA sparse indexer, 4-stream `mHC`, native `MTP` & causal `gqa=8` `DFlash2` (`1×`, `DP=2`, `TP=2`) |
| **`nemochonk` (`NemoChonk-Nano-95B-A7B`)** | [`models/nemochonk/`](models/nemochonk/) | FP8 trunk + MXFP4 MoE + FP8 KV + `MTP depth=3` + Hybrid GDP+DSA L1/L2 prefix cache (`2× TP=2`, paired `HipGraph`) |
| **`muse_glimmer` (`Muse-Glimmer-1.5-30B-NVFP4`)** | [`models/muse_glimmer/`](models/muse_glimmer/) | Fused NVFP4→BF16 `BM=128` WMMA prefill, BF16-WMMA FlashAttention, Split-KV GQA & `DFlash-2` (`k=15`), TP=2 P2P Top-16 merge, paired `HipGraph` (`1×`, `2× TP=2`) |
| **`inkling2` (`Inkling-2-Mini`)** | [`models/inkling2/`](models/inkling2/) | Exact 48-visit `inkling2_loop`, byte-exact `.dynamo` v1 (`p12`, `turbo-v5`, `exl3`) + native `.fitq` v1.0 (`2.89bpw`, `4.70bpw`), `WHT-Q4` KV, NVFP4 QAT & FITQ `DFlash2` (`1×`, `DP=2`, `EP=2`) |

---

## Quick Start

### 1. Build (Inside `magneto-rocm-dev:rocm10.2.0`)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DGPU_TARGETS=gfx1201
cmake --build build -j
ctest --test-dir build -L cpu --output-on-failure
```

### 2. Serve & Benchmark

```bash
# Dual R9700 TP=2 — Qwen4-35B-A3B-FP8 with native MTP
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --tp 2 --spec mtp \
  --model /path/to/Qwen4-35B-A3B-FP8 \
  --port 8080

# Dual R9700 DP=2 — Qwen4-35B-A3B-FITQ-5.00bpw + DFlash2 (shared host-RAM PLE)
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --dp 2 --spec dflash \
  --model /path/to/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq \
  --dflash-model /path/to/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq \
  --port 8080

# Dual R9700 EP=2 — Inkling-2-Mini FITQ 2.89bpw + DFlash2
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --ep 2 --spec dflash \
  --model /path/to/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake.fitq \
  --dflash-model /path/to/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake.fitq \
  --port 8080

# Native greedy T=0 speculative parity check
./build/magneto-bench parity-check \
  --tp 2 --spec dflash \
  --model /path/to/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq \
  --dflash-model /path/to/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq \
  --contexts 128,1024,4096,16384 --batch 1,4,16 --gen-tokens 32
```
