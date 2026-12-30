# Burn scars from satellite: build spec and LinkedIn post

Dec 30, 2026 · @Gab

## What gets built

One command turns two free Sentinel-2 images of Brasília National Park into a burned-area figure in hectares, a queryable dataset and a 35-second before/after video.

The project is done when all of these are true:

- `burnscar run --config configs/pnb_2024.yaml` works from a clean clone, with no account or API key.
- The burned area is reported inside and outside the park, next to the official figure, with the difference explained.
- A YOLO26 model has been scored against the index method on the same fire, whichever one wins.
- `out/before_after.mp4` is ready to upload and every number in the post comes from a gold table.

The measurement comes from a spectral index (dNBR). YOLO is the challenger, because the index is simple, explainable and needs no GPU.

## The fire: Brasília National Park, September 2024

The fire started at about 11:20 on 15 September 2024, and ICMBio’s figure is [1,473 hectares, confirmed by satellite](https://www.brasildefato.com.br/2024/09/26/projeto-da-unb-mostra-niveis-severos-de-poluicao-relacionados-ao-incendio-no-parque-nacional-de-brasilia/). ICMBio said it was [controlled on the night of 18 September](https://sul21.com.br/noticias/meio-ambiente/2024/09/incendio-florestal-no-parque-nacional-de-brasilia-esta-controlado/).

Use the 13 and 23 September scenes. They come from the same satellite and orbit, cover the whole park and have almost no cloud.

| Role | Scene ID | Time (UTC) | Tile cloud |
| --- | --- | --- | --- |
| Before | S2B\_T22LHH\_20240913T133156\_L2A | 13 Sep, 13:36 | 0.001% |
| After | S2B\_T22LHH\_20240923T133143\_L2A | 23 Sep, 13:36 | 0.001% |
| During (optional frame) | S2A\_T22LHH\_20240918T133146\_L2A | 18 Sep, 13:36 | 0.001% |
| Morning of the fire (optional frame) | S2A\_T22LHH\_20240915T132231\_L2A | 15 Sep, 13:26 | 0.002% |

The 15 September image was taken at 10:26 in Brasília, about 54 minutes before the reported start. Its swath misses the western part of the park, so use it for the video only, not for the area.

Two things about the reference figure:

- 1,473 ha was already being [reported while the park was burning](https://www.maisgoias.com.br/cidades/fogo-ja-destruiu-mais-de-14-mil-hectares-do-parque-nacional-de-brasilia/), and one newspaper [printed 2,400 ha](https://edicao.correiobraziliense.com.br/correiobraziliense/2024/09/18/0921d3/pdf/A13-CID-1809-DIG.pdf) on 18 September. Treat it as a comparison, not as ground truth.
- The neighbouring Brasília National Forest [burned earlier in September](https://www.brasildefato.com.br/2024/09/16/incendio-atinge-area-estimada-de-1-2-mil-hectares-do-parque-nacional-de-brasilia/). Its scar is already dark in the 13 September preview, so the pipeline should not count it as new.

## Data and method

### Sources

| Data | Where | Use |
| --- | --- | --- |
| Sentinel-2 L2A, collection `sentinel-2-c1-l2a` | [Earth Search STAC](https://github.com/Element84/earth-search), `https://earth-search.aws.element84.com/v1` | Before and after images, free and without sign-in |
| Federal park boundaries | [ICMBio shapefile, updated 22 Dec 2026](https://www.gov.br/icmbio/pt-br/dados-icmbio/dados_geoespaciais/mapa-tematico-e-dados-geoestatisticos-das-unidades-de-conservacao-federais) | Clip to the park |
| HLS Burn Scars, 804 labelled scenes, CC-BY-4.0 | [Hugging Face](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars) | Train YOLO |

Read only the park window from the cloud-optimised files, not the full 100 MB bands. The park’s bounding box is lon -48.165 to -47.860, lat -15.783 to -15.483.

### Step 1: measure the burn with dNBR

Healthy vegetation reflects near infrared; burned ground reflects shortwave infrared. The [drop in that ratio](https://knowledge.dea.ga.gov.au/notebooks/Real_world_examples/Burnt_area_mapping/) between the two dates marks the scar.

```latex
\mathrm{NBR} = \frac{B8A - B12}{B8A + B12} \qquad \mathrm{dNBR} = \mathrm{NBR}_{before} - \mathrm{NBR}_{after}
```

1. Convert to reflectance first: `value * 0.0001 - 0.1`. The scale and offset are in each asset’s `raster:bands`; skipping the offset distorts the ratio.
2. Use `nir08` (B8A) and `swir22` (B12), both 20 m, on their native EPSG:32722 grid.
3. Mask cloud, cloud shadow, water, defective and no-data pixels in either date, using the `scl` band (classes 0, 1, 3, 6, 8, 9 and 10). Keep class 2 (dark or topographic shadow) and class 7 (unclassified), because fresh burn scars are often given those labels.
4. Compute dNBR and build masks at 0.10, 0.15, 0.20, 0.27 and 0.30.
5. Remove patches under 1 ha, turn the rest into polygons, and compute area in an equal-area projection.

**Choosing the threshold.** Published values run from +0.1 to +0.3 depending on vegetation, so it has to be tested here. Label 200 random points by eye, half inside the candidate scar and half outside. Split them at random into 100 tuning points and 100 test points, each half inside and half outside. Draw all of them inside the park, because that is the figure being reported, and take the 0.10 mask as the candidate scar. Pick the threshold with the best F1 score on the tuning points (if thresholds tie, take the highest), report its F1 on the test points, and record both before comparing with 1,473 ha. Never tune it to match the official figure.

### Step 2: challenge it with YOLO26

Use the semantic model, `yolo26n-sem.pt`, because it labels every pixel and burned area is a pixel count. It [trains on images plus PNG masks](https://docs.ultralytics.com/tasks/semantic), with 255 meaning ignore.

- **Input:** a three-channel false-colour image of B12, B8A and B04 from the after date. Clip reflectance to 0–0.4 and scale to 0–255, identically for training and inference.
- **Labels:** in HLS masks, 1 is burned, 0 is not burned, and -1 becomes 255.
- **Splits:** carve a validation set out of the 540 training scenes. Keep the 264 validation scenes untouched as the test set.
- **Inference:** resample the Brasília image to 30 m to match HLS, tile it at 512 px with overlap, then stitch.
- **Score:** IoU, precision and recall on the HLS test set, and on the 100 Brasília test points.

Expect a drop in Brasília: the training scenes are all from the contiguous United States. YOLO also sees only one date, so it may count the older forest scar. Both are findings worth posting, not bugs to hide.

## Pipeline, repository and tables

![Diagram: Two methods read the same images and meet in one gold table (burn scar pipeline · bronze, silver, gold)](images/chart-dc35aadc302b157d.png)

+ Sentinel-2 scenes, park boundary · Earth Search and ICMBio
+ HLS Burn Scars · 804 labelled US scenes
+ Bronze: clipped bands and metadata · raw values, kept as downloaded
+ Silver: dNBR, mask, polygons · compares both dates, no GPU
+ Silver: YOLO26 mask · reads the after image only
+ Gold: hectares, thresholds and model scores (highlighted) · DuckDB over Parquet, the only source of published numbers
+ Before/after video
+ README and LinkedIn post
+ Sentinel-2 scenes, park boundary → Bronze: clipped bands and metadata
+ HLS Burn Scars → Silver: YOLO26 mask
+ Bronze: clipped bands and metadata → Silver: dNBR, mask, polygons
+ Bronze: clipped bands and metadata → Silver: YOLO26 mask
+ Silver: dNBR, mask, polygons → Gold: hectares, thresholds and model scores
+ Silver: YOLO26 mask → Gold: hectares, thresholds and model scores
+ Gold: hectares, thresholds and model scores → Before/after video
+ Gold: hectares, thresholds and model scores → README and LinkedIn post

Both methods write to the same gold tables, so the comparison is one SQL query.

### Repository

```text
burn-scars/
  CLAUDE.md               rules for Claude Code
  SPEC.md                 this document, exported as Markdown
  LICENSE                 AGPL-3.0
  pyproject.toml          managed with uv, Python 3.12
  configs/pnb_2024.yaml   scene IDs, boundary, thresholds
  src/burnscar/
    cli.py                Typer commands
    ingest.py             STAC lookup, windowed reads, checksums
    indices.py            reflectance, NBR, dNBR
    burned.py             masks, patch filter, polygons, area
    lakehouse.py          Parquet writes, DuckDB views
    labels.py             sample points, scoring
    yolo/                 prepare, train, predict
    video.py              frames and ffmpeg encode
  tests/
  labels/                 hand-labelled points, tracked in git
  data/                   git-ignored
  out/                    figures, video, results.json
```

Libraries: pystac-client, rasterio, rioxarray, geopandas, shapely, duckdb, pyarrow, typer, matplotlib and pytest. Put ultralytics and torch in an optional `yolo` extra, so the main result runs without them.

### Tables

| Table | One row per | Key columns |
| --- | --- | --- |
| `bronze_scenes` | scene and band | scene\_id, band, acquired\_at, scale, offset, sha256, path |
| `silver_burn_polygons` | patch, method and threshold | event\_id, method, threshold, area\_ha, inside\_park, geometry |
| `silver_label_points` | hand-labelled point | point\_id, lon, lat, split, burned, labelled\_at |
| `gold_burn_summary` | event, method and threshold | ha\_inside, ha\_outside, ha\_official, diff\_pct, run\_id |
| `gold_method_scores` | method and test set | iou, precision, recall, f1, n, run\_id |

### Commands

```bash
burnscar ingest  --config configs/pnb_2024.yaml
burnscar detect  --config configs/pnb_2024.yaml
burnscar label   --config configs/pnb_2024.yaml   # writes points to classify
burnscar score   --config configs/pnb_2024.yaml
burnscar video   --config configs/pnb_2024.yaml
burnscar run     --config configs/pnb_2024.yaml   # all steps, using saved labels
```

## Building it with Claude Code

Export this document as Markdown, save it as `SPEC.md` in an empty repository, and paste this prompt:

```text
Read SPEC.md fully before writing code. First create CLAUDE.md from the
"Rules" list in the spec. Then build phase 1 only. Run its checks, show me
the results, commit, and stop so I can review before the next phase.
```

### Rules

- Work one phase at a time and stop at the end of each for review.
- Never invent a result. If a download or a step fails, say so and stop.
- Never change the threshold to get closer to the official figure.
- Every number in the README, video or post is read from a gold table.
- Read scale and offset from the STAC item; do not hard-code them.
- Store the scene IDs, config hash and git commit with every run.
- Keep data, model weights and video out of git. Hand labels are the exception: they live in `labels/` so a fresh clone can reproduce the result.
- Check current Ultralytics docs before writing the dataset YAML.

### Phases

1. **Ingest.** Fetch the before and after windows for B04, B8A, B12 and SCL, plus the park boundary.
   - Passes when both dates share the same grid, the park is fully covered, and a second run downloads nothing.
2. **Detect.** Produce dNBR, masks, polygons and the summary for all five thresholds.
   - Passes when unit tests cover the offset, a known NBR value and the area of a synthetic square.
   - Passes when the national forest scar is not reported as new burn. If it is, investigate before going on.
3. **Label and score.** Generate 200 points with image chips; Gab labels them; score each threshold on the 100 tuning points.
   - Passes when the chosen threshold and its F1 on the 100 test points are saved before the official figure is loaded.
4. **Video.** Render `out/before_after.mp4` from the shot list below.
   - Passes when it plays muted, is readable on a phone, and its numbers match `gold_burn_summary`.
5. **YOLO.** Prepare HLS, train `yolo26n-sem`, predict on Brasília and score both methods.
   - Passes when the test set was never used in training and both methods are scored on the same 100 test points.
6. **Publish.** README with the result, method, limits and one-command setup.
   - Passes when a fresh clone reproduces the hectares.

Phases 1 to 4 are enough for the first post. Phase 5 gives you a second one: “I trained YOLO on American wildfires and tested it on the Cerrado.”

## The before/after video

The video runs 35 seconds at 1080 × 1350, with no sound needed and the scar on screen within three seconds.

| Seconds | On screen | Text |
| --- | --- | --- |
| 0–3 | Fast wipe from before to after, false colour | This is Brasília, 10 days apart |
| 3–9 | True-colour before image, park outline draws in | 13 September 2024 |
| 9–16 | Slow wipe to the after image | 23 September 2024 |
| 16–24 | Burned area fills in, hectare counter climbs | \[HA\] hectares burned inside the park |
| 24–30 | Map beside a bar for each figure | Mine: \[HA\] ha. ICMBio: 1,473 ha |
| 30–35 | Pipeline in one line | Free satellite data, Python, DuckDB. Code is open |

- Render false colour as B12, B8A, B04, so the scar stands out from dry grass.
- Use the same brightness stretch on both dates. Different stretches would exaggerate the change.
- Label false-colour frames “false colour (infrared)”.
- Keep this credit in a corner: “Contains modified Copernicus Sentinel data 2024”.
- Export a still of the 16–24 frame as the cover image.

## The LinkedIn post

Fill every bracket from the gold tables before posting. Pick one language per post; English reaches further abroad, Portuguese fits the story and the local audience.

### English

> On 15 September 2024, a satellite passed over Brasília National Park at 10:26 in the morning. The fire was reported at about 11:20.
>
> Eight days later, another pass let me measure what burned: \[HA\] hectares inside the park.
>
> The official figure from ICMBio is 1,473. Mine is \[DIFF\]% \[higher/lower\], and the most likely reason is \[REASON\].
>
> How it works:
>
> • Two free Sentinel-2 images, 13 and 23 September 2024
>
> • Burned ground reflects infrared light differently, so I compare the two dates pixel by pixel
>
> • I checked the result against 100 points I labelled by hand and kept aside for the test (F1: \[F1\])
>
> • Everything lands in Parquet and DuckDB, so the next fire is a new config file, not a new project
>
> The hardest part was not the detection. It was \[HARDEST PART\].
>
> Code and data are open, link in the comments. Which fire should I run next?
>
> \#DataEngineering #RemoteSensing #Python #Cerrado

### Português

> Em 15 de setembro de 2024, um satélite passou sobre o Parque Nacional de Brasília às 10h26. O incêndio foi registrado por volta das 11h20.
>
> Oito dias depois, outra passagem me permitiu medir o que queimou: \[HA\] hectares dentro do parque.
>
> O número oficial do ICMBio é 1.473. O meu ficou \[DIF\]% \[acima/abaixo\], e o motivo mais provável é \[MOTIVO\].
>
> Como funciona:
>
> • Duas imagens gratuitas do Sentinel-2, de 13 e 23 de setembro de 2024
>
> • O solo queimado reflete o infravermelho de outro jeito, então comparo as duas datas pixel a pixel
>
> • Conferi o resultado com 100 pontos que rotulei à mão e separei para o teste (F1: \[F1\])
>
> • Tudo vai para Parquet e DuckDB: o próximo incêndio é um novo arquivo de configuração, não um novo projeto
>
> O mais difícil não foi detectar a queimada. Foi \[PARTE MAIS DIFÍCIL\].
>
> Código e dados abertos, link nos comentários. Qual incêndio eu analiso agora?
>
> \#EngenhariaDeDados #SensoriamentoRemoto #Python #Cerrado

### First comment

> Code: \[REPO LINK\]. Images: Copernicus Sentinel-2 via Earth Search. Park boundary: ICMBio. Contains modified Copernicus Sentinel data 2024.

### Before you press post

- [ ] All brackets filled from `gold_burn_summary` and `gold_method_scores`
- [ ] Video uploaded directly to LinkedIn, not as a YouTube link
- [ ] Repository public and tested from a fresh clone
- [ ] Posted Tuesday to Thursday, with time free to answer comments

## Risks

| Risk | What to do |
| --- | --- |
| The result is far from 1,473 ha | Publish it anyway, with the threshold table and likely reasons. The official figure may be partial or drawn differently |
| Grass dries between the dates and looks burned | The 10-day gap limits this; the hand-labelled points measure what is left |
| Smoke in the after image | Check the 23 September window by eye; if it is hazy, test 3 October |
| Earth Search is down | It has no service guarantee, so keep the clipped bronze files |
| YOLO licence | Ultralytics is AGPL-3.0, so the whole repository stays open source under it |

## Sources

Scene IDs, times, cloud cover, footprints and band scaling were read from the Earth Search API on 30 December 2026. The full-resolution bands have not been processed yet, so no burned-area result exists so far.

- [Brasil de Fato: 1,473 ha, start time](https://www.brasildefato.com.br/2024/09/26/projeto-da-unb-mostra-niveis-severos-de-poluicao-relacionados-ao-incendio-no-parque-nacional-de-brasilia/)
- [Sul21 / Agência Brasil: fire controlled](https://sul21.com.br/noticias/meio-ambiente/2024/09/incendio-florestal-no-parque-nacional-de-brasilia-esta-controlado/)
- [ICMBio: geospatial data](https://www.gov.br/icmbio/pt-br/dados-icmbio/dados_geoespaciais/mapa-tematico-e-dados-geoestatisticos-das-unidades-de-conservacao-federais)
- [Element 84: Earth Search](https://github.com/Element84/earth-search)
- [Digital Earth Australia: burnt area mapping](https://knowledge.dea.ga.gov.au/notebooks/Real_world_examples/Burnt_area_mapping/)
- [HLS Burn Scars dataset card](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars)
- [Ultralytics: semantic segmentation](https://docs.ultralytics.com/tasks/semantic)
- [Ultralytics: licensing](https://www.ultralytics.com/licensing)
