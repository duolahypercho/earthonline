struct GroundPaths {
    east: vec4f,
    south: vec4f,
    grid: vec4f,
    cells: array<vec2u, PATH_CELLS>,
    strokes: array<GroundStroke>,
}
// Raster keeps the original native structured-buffer layout. The table's
// offset is unused here, since this binding already starts at the axes.
fn path_east(table: PathTable) -> vec4f { return ground_paths.east; }
fn path_south(table: PathTable) -> vec4f { return ground_paths.south; }
fn path_grid(table: PathTable) -> vec4f { return ground_paths.grid; }
fn path_cell(table: PathTable, cell: u32) -> vec2u { return ground_paths.cells[cell]; }
fn path_stroke(table: PathTable, row: u32) -> GroundStroke { return ground_paths.strokes[row]; }
