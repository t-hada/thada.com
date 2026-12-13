/**
 * 図書館のレイアウト（data/library_layout.json）
 *
 * 座標系: 床面が y=0、x が東向き、z が南向き（入口側）。単位はメートル。
 * yaw_deg は y 軸まわりの回転で、0 のとき家具の正面が +z（南）を向く。
 */

export interface RoomLayout {
  width_m: number;
  depth_m: number;
  height_m: number;
}

export interface EntranceLayout {
  x_m: number;
  width_m: number;
}

export interface SpawnPoint {
  x_m: number;
  z_m: number;
  yaw_deg: number;
}

export interface ShelfLayout {
  id: string;
  x_m: number;
  z_m: number;
  yaw_deg: number;
  length_m: number;
  depth_m: number;
  height_m: number;
  levels: number;
  /** 両面書架なら背面にも同じ段を持つ */
  double_sided: boolean;
}

export interface TableLayout {
  id: string;
  x_m: number;
  z_m: number;
  yaw_deg: number;
  length_m: number;
  depth_m: number;
  height_m: number;
}

/** 椅子を並べた閲覧机。椅子は長辺の両側に chairs_per_side 脚ずつ置く */
export interface ReadingTableLayout {
  id: string;
  x_m: number;
  z_m: number;
  yaw_deg: number;
  length_m: number;
  depth_m: number;
  height_m: number;
  chairs_per_side: number;
}

/** 床に本を積む区画（積ん読・収まりきらない本） */
export interface FloorStackArea {
  id: string;
  x_m: number;
  z_m: number;
  width_m: number;
  depth_m: number;
}

export interface LibraryLayout {
  room: RoomLayout;
  entrance: EntranceLayout;
  spawn: SpawnPoint;
  shelves: ShelfLayout[];
  tables: TableLayout[];
  reading_tables: ReadingTableLayout[];
  tsundoku_area: FloorStackArea;
  overflow_area: FloorStackArea;
}
