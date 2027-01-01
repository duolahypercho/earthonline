//! A project supplies page names, the current page's rows, and a summary.
//! It consumes PanelHit on the same viewport as the game.
use super::*;

/// A project's contribution to the shared game viewport. Route input through
/// the exact panel used on the last draw, even if project data has since changed.
pub trait EditorProject {
    fn editor_panel(&mut self) -> Option<PhotoPanel>;
    fn editor_event(&mut self, page: usize, hit: PanelHit, wheel: Option<f64>);

    fn editor_pointer(
        &mut self,
        displayed: &PhotoPanel,
        viewport: [u32; 2],
        pos: [f32; 2],
        wheel: Option<f64>,
    ) -> bool {
        if displayed.title.is_none() { return false; }
        let vp = Viewport { w: viewport[0] as f32, h: viewport[1] as f32 };
        let Some(hit) = hit_test(displayed, vp, pos) else { return false };
        self.editor_event(displayed.tab, hit, wheel);
        true
    }
}

impl PhotoPanel {
    pub fn editor(
        pages: impl IntoIterator<Item = impl Into<String>>,
        tab: usize,
        mut rows: Vec<PhotoRow>,
        selected: usize,
        summary: String,
        toast: Option<String>,
    ) -> Option<Self> {
        let tabs: Vec<String> = pages.into_iter().map(Into::into).collect();
        let title = tabs.get(tab)?.clone();
        if rows.is_empty() {
            rows.push(PhotoRow::new("No entries", String::new(), None));
        }
        Some(Self {
            title: Some(title),
            summary,
            tabs,
            tab,
            nav: true,
            selected: selected.min(rows.len() - 1),
            rows,
            toast,
            ..Default::default()
        })
    }
}

#[test]
fn engine_dock_accepts_an_unrelated_project_in_the_shared_ui() {
    use crate::{Input, Screen, Ui};
    const PAGES: [&str; 3] = ["Workspace", "Rig", "Lens"];
    struct Studio { aperture: u8 }
    impl EditorProject for Studio {
        fn editor_panel(&mut self) -> Option<PhotoPanel> {
            PhotoPanel::editor(
                PAGES,
                1,
                vec![PhotoRow::new("Aperture", format!("f/{}", self.aperture), None)],
                12,
                "Studio".into(),
                None,
            )
        }
        fn editor_event(&mut self, page: usize, hit: PanelHit, wheel: Option<f64>) {
            if let (1, PanelHit::Row { index: 0, side: 1 }, None) = (page, hit, wheel) {
                self.aperture = (self.aperture / 2).max(1);
            }
        }
    }
    let mut studio = Studio { aperture: 8 };
    let panel = studio.editor_panel().unwrap();
    assert_eq!(panel.selected, 0);
    assert_eq!(panel.title.as_deref(), Some("Rig"));
    let vp = Viewport { w: 1280., h: 720. };
    assert_eq!(hit_test(&panel, vp, [28., 56.]), Some(PanelHit::Tab(0)));
    assert_eq!(
        hit_test(&panel, vp, [1240., 104.]),
        Some(PanelHit::Row { index: 0, side: 1 })
    );
    assert_eq!(hit_test(&panel, vp, [560., 310.]), None);
    assert!(PhotoPanel::editor(PAGES, 3, vec![], 0, String::new(), None).is_none());
    assert!(!studio.editor_pointer(&panel, [1280, 720], [560., 310.], None));
    assert_eq!(studio.aperture, 8);
    assert!(studio.editor_pointer(&panel, [1280, 720], [1240., 104.], None));
    let changed = studio.editor_panel().unwrap();
    assert_eq!(changed.rows[0].value, "f/4");
    let Some((device, queue)) = crate::tests::test_device() else {
        eprintln!("Skipping GPU presentation, no adapter");
        return;
    };
    let mut ui = Ui::new(&device, &queue, None, None, None);
    ui.set_screen(Screen::Hud);
    let format = wgpu::TextureFormat::Bgra8Unorm;
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("neutral project"),
        size: wgpu::Extent3d {
            width: 1280,
            height: 720,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1280 * 720 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut prior = None;
    for (index, p) in [panel, changed].into_iter().enumerate() {
        ui.photo = Some(p);
        let mut enc = device.create_command_encoder(&Default::default());
        ui.prepare(&device, &queue, &mut enc, 1280, 720, &Input::default());
        ui.draw(&device, &mut enc, &view, format, None);
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(1280 * 4),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        queue.submit([enc.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        {
            let pixels = buffer.slice(..).get_mapped_range().unwrap();
            let a = |x: usize, y: usize| pixels[(1280 * y + x) * 4 + 3];
            assert!(a(14, 80) > 220 && a(1260, 440) > 220);
            assert_eq!(a(640, 360), 0, "the play view must stay uncovered");
            let edited_row: Vec<_> = (86..132)
                .flat_map(|y| pixels[((1280 * y + 950) * 4)..((1280 * y + 1270) * 4)].iter().copied())
                .collect();
            if let Some(first) = prior.replace(edited_row) {
                assert!(first != *prior.as_ref().unwrap(), "the edited value must change pixels");
            }
            eprintln!("neutral editor frame {index} confirmed");
        }
        buffer.unmap();
    }
}
