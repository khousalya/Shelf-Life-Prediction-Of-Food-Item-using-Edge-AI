# Raspberry Pi 5 runtime

Use Raspberry Pi OS 64-bit and its system camera packages. The setup script installs
the application requirements and leaves TFLite runtime selection explicit because
wheel availability depends on the OS and Python ABI. Avoid `requirements.txt` at the
repository root on the Pi: it is for development/model serving and is not the Pi
runtime manifest.

1. Copy the repository and the existing `ml/rsl_multimodal` model bundle to the Pi.
   Also transfer `artifacts/produce_identity/best.onnx`; its embedded ONNX `names`
   metadata supplies the class labels. No separate labels file is required. Run inference
   with `onnxruntime` on `CPUExecutionProvider`; the detector executes locally on the Pi.
2. Before first startup against an existing database, copy `database.db` to a dated
   backup (for example `cp database.db database.db.pre-edge-$(date +%Y%m%d%H%M%S)`).
   Migrations add columns/tables and preserve existing rows.
3. Run `bash deploy/raspberry-pi/setup.sh`.
4. Install a TFLite runtime for the selected Raspberry Pi OS/Python version, then
   convert the existing Keras banana models on a TensorFlow-capable build machine:
   `python scripts/export_banana_tflite.py`. Copy the outputs under
   `artifacts/pi_models/`. The edge inference service prefers those TFLite exports
   and falls back to the original Keras artifacts when TensorFlow is installed.
5. Configure a secret and device token in `.env` (never commit the populated file).
   Set `SHELFLIFE_TOKEN` there for the sensor service. Optional manual humidity must
   be explicitly set as `SHELFLIFE_MANUAL_HUMIDITY=<measured demo value>` and is
   recorded as `manual-demonstration`.
6. `python tools/pi_hardware.py --humidity 60` checks sensors; `python
   tools/camera_diagnostic.py --capture` checks/captures the CSI camera. A fallback
   image must be copied to the Pi and supplied to `tools/pi_edge_agent.py --image`;
   inference still runs locally.
7. Set the RSL model to `models/fusion_blocked_full_float16.tflite`. Fusion requires
   real temperature, humidity and a gas feature in the training scale plus its rolling
   history. MQ135 ADC raw counts are not that feature. Until calibration reproduces
   training units, the app reports missing fusion inputs and does not emit a trained
   RSL number.
8. Start with `bash tools/serve.sh` after providing its `.env`, or install the supplied
   service files with systemd. Check with `bash deploy/raspberry-pi/health_check.sh`.

The Pi runtime requirements include `onnxruntime` for the YOLO11m produce detector.
Install the deployment manifest and check the runtime with:

```bash
.venv-pi/bin/python -m pip install -r deploy/raspberry-pi/requirements.txt
.venv-pi/bin/python -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
```

The local model smoke test (also run in inference-only mode, no sensor inputs required) is:

```bash
.venv-pi/bin/python -c "from shelflife.produce_classifier import ProduceClassifier; p=ProduceClassifier('artifacts/produce_identity/best.onnx'); print(p.error or p.predict(__import__('numpy').zeros((480,640,3), dtype='uint8')))"
```

The detector expects the existing `best.onnx` with input `[1,3,640,640]`, NMS output
`[1,300,6]`, and its embedded class names. To use another deployed ONNX file, set
`PRODUCE_IDENTITY_MODEL_DIR` to its containing directory (or configure that path in the
Flask environment). `PRODUCE_CONFIDENCE_THRESHOLD` defaults to 0.25.

The BME280 is initialized with Adafruit's `adafruit-circuitpython-bme280` driver at
I2C address `0x76`; the library reports temperature, pressure and relative humidity.
The driver validates the BME280 chip ID (`0x60`), unlike the BMP280-only driver that
caused the reported mismatch. The installed runtime requirements include this driver.
No manual humidity argument or environment variable is needed when the BME280 humidity
reading is valid. Use the explicit manual value only if the BME280 humidity channel is
unavailable; the uploaded reading will carry `humidity_source=manual-demonstration`.

The sensor process can be started interactively with
`.venv-pi/bin/python tools/pi_sensor_agent.py`. Configure a device bearer token as
`SHELFLIFE_TOKEN`; optionally set `SHELFLIFE_HUMIDITY_SENSOR=sht31` for a secondary
humidity device, or explicitly set `SHELFLIFE_MANUAL_HUMIDITY` for fallback. To map ADC readings to the
training-run gas feature, supply both `SHELFLIFE_GAS_ADC_AT_152` and
`SHELFLIFE_GAS_ADC_AT_193` from measured calibration references. This is a user-set
linear mapping into the recorded model feature range, not a physical ppm calibration.
Start continuous reporting every 60 seconds with
`.venv-pi/bin/python tools/pi_sensor_agent.py --url "$SHELFLIFE_URL" --interval 60`.
Start local inference/sync with the existing `tools/pi_edge_agent.py` command. An
explicit `--image` takes priority over the CSI camera. A configured
`SHELFLIFE_FALLBACK_IMAGE` is only used after camera failure and is recorded as a
fallback. Explicit and fallback images have no asserted capture time.

## Banana item variety metadata

No trained variety artifact is bundled. The item form supports an explicit manual
selection of Elakki, Other, or Unknown. Selecting Elakki is a user assertion, not a
classifier result. The ripeness training data available in this repository does not
record banana cultivar, so ripeness and days-to-ripen outputs are not validated for a
particular variety. With Unknown or Other, the agent returns the visual advisory and
does not run banana-specific predictions. The Pi reads this selection from the
authenticated item metadata endpoint using the existing `--item-id` and
`SHELFLIFE_TOKEN` setup; no new command flag is needed.

The days-to-ripen model still requires the original 39-value preprocessed vector via
the existing `--sensor39` option. The 27-feature RSL vector is not interchangeable.
Fusion RSL also requires five recent historical readings, including a calibrated
training-scale `gas_feature`; raw `mq135_adc` does not satisfy that input. Local RSL
history ignores readings older than ten minutes by default; adjust
`SHELFLIFE_RSL_MAX_READING_AGE_SECONDS` only to a justified operational window.

## Produce identity model

The existing trained detector is `artifacts/produce_identity/best.onnx` (YOLO11m). The
runtime reads the trained class names from ONNX metadata, letterboxes RGB to 640×640 with
114 padding, and returns every detection above the configured threshold with coordinates
mapped back to the original photograph. Do not train or substitute a different classifier
for this deployed detector.

The existing banana models are separate and only run when the identity model returns
`banana`. The shelf-life fusion model's experiment covers a banana-only 11-day run;
its output remains explicitly out of validation scope for all other produce.

## Banana variety routing

No verified banana-variety model is bundled. A configured `BANANA_VARIETY_MODEL_FILE`
is optional. The tracked-item form can explicitly label a banana as Elakki to permit
the existing pipeline; the dashboard reports this as user-selected with no fabricated
confidence and explains the cultivar-validation limitation. Unknown or Other varieties
remain on the advisory-only path. Never treat YOLO's generic Banana class as a cultivar.

Recognised other varieties remain on the advisory-only path. The dashboard records
the variety status, selected route, colour/brown/dark observations, and advisory text.
The local colour checks are observations, not a trained freshness or food-safety model.
