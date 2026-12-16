#!/usr/bin/env bash
# Pin numpy<1.24 in the calvin env (CALVIN/tacto use the removed np.int alias)
~/mamba/envs/calvin/bin/python -m pip install -q "numpy<1.24"
~/mamba/envs/calvin/bin/python -c "import numpy, calvin_env.camera.tactile_sensor; print('numpy', numpy.__version__, 'tactile import OK')" 2>&1 | tail -3
