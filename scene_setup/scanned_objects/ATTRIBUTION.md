# 扫描物体来源

这些网格由 Google Scanned Objects 数据集派生：

> Laura Downs, Anthony Francis, Nate Koenig, Brandon Kinman, Ryan Hickman, Krista Reymann,
> Thomas B. McHugh, Vincent Vanhoucke. *Google Scanned Objects: A High-Quality Dataset of 3D
> Scanned Household Items.* ICRA 2022. arXiv:2204.11918.

- **获取途径：** 从 MuJoCo 转换版 <https://github.com/kevinzakka/mujoco_scanned_objects> 下载，只下载了每个物体的 `model_collision_*.obj`（凸分解后的部件）。该仓库的 3D 网格采用 **CC-BY 4.0**，XML 采用 MIT。
- **本项目的修改：** 用 `scene_setup/import_scanned.py` 把这些部件合并，求凸包，缩放到最长边 70 mm，并把凸包实体的质心移到原点。只保留顶点；质量（60 g）在场景中设定。

| 文件 | 原物体 |
| --- | --- |
| dog.obj | Dog |
| elephant.obj | Elephant |
| squirrel.obj | Squirrel |
| lion.obj | Schleich_Lion_Action_Figure |
| rhino.obj | Schleich_African_Black_Rhino |
| triceratops.obj | Great_Dinos_Triceratops_Toy |
| dino.obj | Dino_3 |
| android.obj | Android_Figure_Orange |
| yoshi.obj | Nintendo_Yoshi_Action_Figure |
| shark.obj | Shark |
| dipper.obj | Cole_Hardware_Mini_Honey_Dipper |
| hammer_ball.obj | HAMMER_BALL |
| kong.obj | Kong_Puppy_Teething_Rubber_Small_Pink |
| rattle.obj | BIRD_RATTLE |
| ladybug.obj | LADYBUG_BEAD |
| snail.obj | SNAIL_MEASURING_TAPE |
