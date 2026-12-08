# FEDEMO-TS Adapter for EdgeCloudSim v5.0

This adapter connects the official Java EdgeCloudSim sample application to the Python FEDEMO-TS policy engine.

## Why v5.0

The adapter targets the current v5.0 code line rather than the manuscript's older v1.1 environment. EdgeCloudSim v5.0 uses the newer CloudSim code line and current Java tooling. Record the exact EdgeCloudSim commit/hash used for final experiments.

## Install

```bash
git clone --branch v5.0 https://github.com/CagataySonmez/EdgeCloudSim.git ~/EdgeCloudSim
./scripts/install_into_edgecloudsim.sh ~/EdgeCloudSim
./scripts/verify_adapter.sh ~/EdgeCloudSim
```

`install_into_edgecloudsim.sh` copies five Java classes into `sample_app2` and patches the sample factory construction in `MainApp.java`. A backup of the original `MainApp.java` is retained.

## Run

Terminal 1:

```bash
FEDEMO_NODES=20 FEDEMO_SEED=42 ./scripts/start_bridge.sh
```

Terminal 2:

```bash
FEDEMO_SEED=42 ./scripts/run_sample_app2.sh ~/EdgeCloudSim
```

## Classes

- `FedemoPolicyClient.java`: persistent TCP client.
- `FedemoRuntime.java`: scheduler state extraction and completion feedback.
- `FedemoEdgeOrchestrator.java`: local/peer/cloud VM placement.
- `FedemoMobileDeviceManager.java`: sends completed-task outcome to Python.
- `FedemoScenarioFactory.java`: injects FEDEMO components into sample_app2.

## Important modeling declarations

The adapter does not claim physical energy measurement. Task energy is the paper-specific analytical energy model. Free memory and bandwidth state are proxies derived from values available through the stock simulator API. Service class/deadline mapping is explicit and configurable. Report these assumptions in the paper whenever Java-adapter results are used.

## Verification

`verify_adapter.sh` compiles the modified sample application. A compile failure should be resolved before running final experiments; no Java result should be reported from an unverified adapter build.
