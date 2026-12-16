 # UNet inpainting: data

Real AFM height scans from public datasets, used alongside the hackathon
images to train the UNet. `data.py` loads everything it trains on.

## Needs updating

1. Re-validate the same model (`unet_main`) with an equal weighting of nrmse,
   nmae, psnr, ssim, pearson, crps, calib_error, coverage_90 and
   unc_err_corr, giving two models to compare in a notebook.
2. Make both models callable through the main pipeline.

## Datasets used

| Folder in `data/raw_scans/` | Material | Source |
|---|---|---|
| `cardiff_diamond_ncd` | boron-doped nanocrystalline diamond | [figshare 27277563](https://research-data.cardiff.ac.uk/articles/dataset/Data_for_Inhomogeneities_across_boron-doped_nanocrystalline_diamond_films_/27277563) |
| `cardiff_diamond_aln` | diamond seeding / early growth on AlN | [figshare 27052675](https://research-data.cardiff.ac.uk/articles/dataset/Thick_adherent_diamond_films_on_AlN_with_low_thermal_barrier_resistance_-_data/27052675) |
| `dtu_oxide_films` | TiO2 and ZnO thin films | [figshare 24573367](https://data.dtu.dk/articles/dataset/Understanding_the_light_induced_hydrophilicity_of_metal-oxide_thin_films_Data/24573367) |
| `sheffield_mapbi3` | MAPbI3 perovskite films | [figshare 31890619](https://orda.shef.ac.uk/articles/dataset/Ammonium_thiocyanate_enables_i_in-situ_i_structural_templating_of_MAPbI_sub_3_sub_i_via_i_quasi-2D_perovskite_scaffold/31890619) |
| `sheffield_perovskite_led` | BABr / CsPbBr3 perovskite films | [figshare 23946990](https://orda.shef.ac.uk/articles/dataset/The_role_of_the_organic_cation_in_developing_efficient_green_perovskite_LEDs_based_on_2D_3D_perovskite_heterostructures/23946990) |
| `sheffield_ba2mapb2i7` | BA2MAPb2I7 perovskite films | [figshare 32923832](https://orda.shef.ac.uk/articles/dataset/Crystal-Growth-Controlled_Exciton_Funneling_in_BA_sub_2_sub_MAPb_sub_2_sub_I_sub_7_sub_Ruddlesden_Popper_Perovskite_Thin_Films/32923832) |
| `bcp_pe_b_peo` | PE-b-PEO block copolymer films (3 scans kept) | raw data deposit for "A Pathway Toward Sub-10 nm Surface Nanostructures Utilizing Block Copolymer Crystallization Control" |

## Excluded data

Scans left out by hand (incomplete scans, and block-copolymer scans that don't
look like the challenge surfaces) are listed, with the reason, in
`CONFIG["removed"]` in `build_real_dataset.py` (`removed_table()` in
`pipeline.ipynb` shows them). Their raw files are kept in
`data/raw_scans/<source>/`; the loaders (`load_real_dataset`, `load_split`,
`data.load_data`) always leave them out.

## Rebuilding the data

The data folders are not in git (see `.gitignore`). To rebuild them, download
the datasets above into `data/raw_scans/<folder>/`, then run:

    python build_real_dataset.py    # -> data/training_data/real_scans.npz
    python split.py                 # -> data/training_data/split.json
