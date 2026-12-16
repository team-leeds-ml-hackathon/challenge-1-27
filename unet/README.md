 # UNet inpainting: data

Real AFM height scans from public datasets, used alongside the hackathon
images to train the UNet. `data.py` loads everything it trains on.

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
| `luna_afmlevel` | afMLevel AFM maps, 256x256, levelled (137 incl. cropped/flipped copies) | Luna Wang, team OneDrive "Waals epitaxy of 2D materials&afmlevel dataset"; licence: ask Luna |
| `luna_rajan2025_tise2` | TiSe2 / TiTe2 / Cr2Te3 2D-material films, Rajan 2025, 256x256 (62 incl. copies) | same OneDrive folder; Luna's original manifest is `data/raw_scans/luna_wang_manifest.json` |

## Excluded data

Scans left out by hand are listed, with the reason, in `CONFIG["removed"]` in
`build_real_dataset.py` (`removed_table()` in `pipeline.ipynb` shows them).
Their raw files are kept in `data/raw_scans/<source>/`; the loaders
(`load_real_dataset`, `load_split`, `data.load_data`) always leave them out.

Two downloaded sources are excluded completely:

- `prx_tio2`: mixed-phase TiO2, [Zenodo 15235592](https://zenodo.org/records/15235592) (fig. 1a,b)
- `ito_pyramids`: textured ITO inverted pyramids, [Zenodo 24483404](https://zenodo.org/records/24483404)

## Rebuilding the data

The data folders are not in git (see `.gitignore`). To rebuild them, download
the datasets above into `data/raw_scans/<folder>/`, then run:

    python build_real_dataset.py    # -> data/training_data/real_scans.npz
    python split.py                 # -> data/training_data/split.json
