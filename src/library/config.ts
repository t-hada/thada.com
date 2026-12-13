/** 3D の図書館の調整値。寸法はメートル、時間は秒、角度はラジアン */

export const PLAYER = {
  radius_m: 0.25,
  eye_height_m: 1.55,
  walk_speed_m_per_s: 1.5,
  run_speed_m_per_s: 2.6,
  /** 速度が目標値へ近づく速さ。大きいほど加減速が急になる */
  acceleration_per_s: 7,
  /** ドラッグで見回すときの感度。マウスはドラッグ方向へ、タッチは掴んで動かす向きに回る */
  drag_look_rad_per_px: 0.0042,
  pitch_limit_rad: (80 * Math.PI) / 180,
} as const;

export const SELECTION = {
  max_distance_m: 2.4,
  /** これ以下の移動量で離したらドラッグではなくクリック（タップ）とみなす */
  click_max_travel_px: 6,
} as const;

export const VIEW = {
  vertical_fov_deg: 62,
  /** 縦長の画面でもこれ以上の横の視野角を保つ */
  min_horizontal_fov_deg: 70,
  max_vertical_fov_deg: 100,
} as const;

export const JOYSTICK = {
  radius_px: 48,
} as const;

export const FURNITURE = {
  board_thickness_m: 0.02,
  plinth_height_m: 0.08,
  bay_target_length_m: 0.9,
  table_top_thickness_m: 0.04,
  table_leg_m: 0.05,
} as const;

export const CHAIR = {
  size_m: 0.44,
  seat_height_m: 0.45,
  back_height_m: 0.92,
  gap_from_table_m: 0.04,
} as const;

/** 館内の雰囲気（照明・霧・色） */
export const ATMOSPHERE = {
  background_color: '#120d09',
  fog_near_m: 5,
  fog_far_m: 15,
  lamp_color: '#ffcf8f',
  pendant_intensity: 2.6,
  pendant_distance_m: 5.5,
  pendant_drop_m: 0.55,
  desk_lamp_intensity: 1.4,
  hemisphere_intensity: 0.55,
  ambient_intensity: 0.18,
  contact_shadow_opacity: 0.6,
} as const;

export const SHELF_PLACEMENT = {
  /** 1段に並べる冊数の上限。少ない冊数でも館内全体に散らばるようにする */
  max_books_per_row: 9,
  side_margin_m: 0.02,
  gap_min_m: 0.001,
  gap_max_m: 0.012,
  front_jitter_m: 0.015,
  /** 段の端の本が傾く確率と最大角度 */
  lean_probability: 0.35,
  lean_max_rad: (9 * Math.PI) / 180,
  /** 段の中で横積みにする確率 */
  lying_probability: 0.07,
  /** 目の高さに近い段から埋める基準の高さ */
  preferred_row_height_m: 1.15,
} as const;

export const STACK_PLACEMENT = {
  max_books_per_stack: 6,
  yaw_jitter_rad: (14 * Math.PI) / 180,
  offset_jitter_m: 0.02,
  stack_spacing_m: 0.24,
} as const;

export const HELD_BOOK = {
  /** 手元の本だけを描く描画レイヤー。棚にめり込まないよう奥行きを消してから最前面に描く */
  overlay_layer: 1,
  distance_m: 0.42,
  min_distance_m: 0.26,
  max_distance_m: 0.8,
  drop_below_eye_m: 0.02,
  rotate_rad_per_px: 0.008,
  zoom_m_per_wheel_unit: 0.0006,
  open_angle_rad: (165 * Math.PI) / 180,
  open_extra_distance_m: 0.14,
  /** 開いた本の寄せ方。横長はパネルが右にあるので左へ、縦長はパネルが下にあるので上へ */
  open_offset_landscape: { right_m: -0.09, up_m: 0 },
  open_offset_portrait: { right_m: 0, up_m: 0.25 },
} as const;

export const ANIMATION = {
  pull_s: 0.35,
  to_hand_s: 0.65,
  open_s: 0.6,
  return_to_pull_s: 0.6,
  return_insert_s: 0.35,
  /** 本棚から引き出す距離のうち本の幅に足す余裕 */
  pull_clearance_m: 0.04,
  lift_height_m: 0.18,
} as const;

export const TEXTURE = {
  px_per_mm: 4,
  max_px: 1024,
} as const;
