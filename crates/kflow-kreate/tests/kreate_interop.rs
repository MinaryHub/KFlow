use kflow_kreate::read_kreate_or_cad_bytes;
use kflow_model::PartRole;

#[test]
fn test_kreate_and_obj_import_with_smart_roles() {
    let obj = "\
o Porous_Filter_Mesh
v 0.0 0.0 0.0
v 0.1 0.0 0.0
v 0.1 0.1 0.0
v 0.0 0.1 0.0
v 0.0 0.0 0.02
v 0.1 0.0 0.02
v 0.1 0.1 0.02
v 0.0 0.1 0.02
f 1 3 2
f 1 4 3
f 5 6 7
f 5 7 8
f 1 2 6
f 1 6 5
f 2 3 7
f 2 7 6
f 3 4 8
f 3 8 7
f 4 1 5
f 4 5 8
";
    let parts = read_kreate_or_cad_bytes("filter.obj", obj.as_bytes(), None, 1)
        .expect("OBJ import succeeds");
    assert_eq!(parts.len(), 1);
    match &parts[0].role {
        PartRole::PorousFilter { loss_coeff } => {
            assert!(*loss_coeff > 0.0);
        }
        other => panic!("expected PorousFilter role, got {other:?}"),
    }
}
