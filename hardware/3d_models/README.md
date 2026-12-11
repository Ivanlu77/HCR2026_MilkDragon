# 3D models

Names use lowercase snake_case. Geometry and binary print assets were preserved
byte-for-byte; the supplied files were only moved or renamed. Original head
notes were converted from text to Markdown.

| Group | Contents |
|---|---|
| [structural_parts/](structural_parts/) | Collector, edges and support, grouped from the original filenames |
| [head_mount/](head_mount/) | Original head holder and its explicitly named v2 |
| [imu_mount/](imu_mount/) | IMU platform 01 and 02; their assembly relationship is unconfirmed |
| [naiwa_head_p2s/](naiwa_head_p2s/README.md) | Head shell, split parts, reference previews and four 3MF print plates |

## Original names

| Original path under `Hardware/` | Current path under `hardware/` |
|---|---|
| `3D-Models/HCRsupporter2.stl` | `3d_models/structural_parts/support_02.stl` |
| `3D-Models/HCR_collector.stl` | `3d_models/structural_parts/collector.stl` |
| `3D-Models/HCR_edges.stl` | `3d_models/structural_parts/edges.stl` |
| `3D-Models/HeadHolder.stl` | `3d_models/head_mount/head_holder.stl` |
| `3D-Models/HeadHolder_v2.stl` | `3d_models/head_mount/head_holder_v2.stl` |
| `3D-Models/IMUplatform1.stl` | `3d_models/imu_mount/imu_platform_01.stl` |
| `3D-Models/IMUplatform2.stl` | `3d_models/imu_mount/imu_platform_02.stl` |
| `3D-Models/naiwa_head_P2S/naiwa_head_color_reference.glb` | `3d_models/naiwa_head_p2s/naiwa_head_color_reference.glb` |
| `3D-Models/naiwa_head_P2S/naiwa_head_parts.png` | `3d_models/naiwa_head_p2s/naiwa_head_parts.png` |
| `3D-Models/naiwa_head_P2S/naiwa_head_plates.png` | `3d_models/naiwa_head_p2s/naiwa_head_plates.png` |
| `3D-Models/naiwa_head_P2S/naiwa_head_shell.stl` | `3d_models/naiwa_head_p2s/naiwa_head_shell.stl` |
| `3D-Models/naiwa_head_P2S/README.txt` | `3d_models/naiwa_head_p2s/README.md` |
| `3D-Models/naiwa_head_P2S/parts/naiwa_head_base_left.stl` | `3d_models/naiwa_head_p2s/parts/naiwa_head_base_left.stl` |
| `3D-Models/naiwa_head_P2S/parts/naiwa_head_base_right.stl` | `3d_models/naiwa_head_p2s/parts/naiwa_head_base_right.stl` |
| `3D-Models/naiwa_head_P2S/parts/naiwa_head_face.stl` | `3d_models/naiwa_head_p2s/parts/naiwa_head_face.stl` |
| `3D-Models/naiwa_head_P2S/parts/naiwa_head_front.stl` | `3d_models/naiwa_head_p2s/parts/naiwa_head_front.stl` |
| `3D-Models/naiwa_head_P2S/parts/naiwa_head_left.stl` | `3d_models/naiwa_head_p2s/parts/naiwa_head_left.stl` |
| `3D-Models/naiwa_head_P2S/parts/naiwa_head_right.stl` | `3d_models/naiwa_head_p2s/parts/naiwa_head_right.stl` |
| `3D-Models/naiwa_head_P2S/parts/print_first_mast_test_ring.stl` | `3d_models/naiwa_head_p2s/parts/print_first_mast_test_ring.stl` |
| `3D-Models/naiwa_head_P2S/plates/plate1_face+test_ring.3mf` | `3d_models/naiwa_head_p2s/plates/plate_01_face_and_test_ring.3mf` |
| `3D-Models/naiwa_head_P2S/plates/plate2_front.3mf` | `3d_models/naiwa_head_p2s/plates/plate_02_front.3mf` |
| `3D-Models/naiwa_head_P2S/plates/plate3_left+right.3mf` | `3d_models/naiwa_head_p2s/plates/plate_03_left_and_right.3mf` |
| `3D-Models/naiwa_head_P2S/plates/plate4_base_left+base_right.3mf` | `3d_models/naiwa_head_p2s/plates/plate_04_base_left_and_right.3mf` |

## Manufacturing information to confirm

- For the seven standalone STL files, units, print material, layer height,
  infill, fasteners and actual installed variant were not supplied.
- Numbered IMU platforms may be different components or alternatives; neither
  is marked as obsolete or selected without assembly evidence.
- The head set specifies millimetres, but its original notes say it has not
  been test-sliced or printed. See its README for fit and clearance assumptions.
- Editable CAD sources and the referenced head generator were not supplied.
