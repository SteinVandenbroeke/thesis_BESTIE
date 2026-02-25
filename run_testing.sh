uv pip install "numpy<2.0.0"
ln -s $(python -c "import numpy; print(numpy.get_include())")/numpy .run_venv/include/numpy
uv pip install chainercv==0.13.1 --no-build-isolation
uv pip install -r requirements.txt
mkdir -p .run_venv/include


source .runvenv/bin/activate
python testing.py --root_dir your_dataset_root --backbone hrnet48 --resume pretrained_models/BESTIE_HRNet48_image_label.pt
