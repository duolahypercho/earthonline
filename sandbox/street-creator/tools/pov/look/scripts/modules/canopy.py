"""Keep whole-tree instancing. Bake only the nested leaf instances per prototype."""
def consolidate():
    import bpy
    groups={}
    for ob in bpy.data.objects:
        for mod in ob.modifiers:
            if mod.type=="NODES" and mod.name=="Leaves" and mod.node_group:
                groups[mod.node_group.name]=mod.node_group
    changed=0
    for name,group in groups.items():
        for nd in list(group.nodes):
            if nd.type!="GROUP_OUTPUT" or not nd.is_active_output:continue
            for socket in nd.inputs:
                if socket.type!='GEOMETRY' or not socket.links:continue
                link=socket.links[0]
                if link.from_node.bl_idname=="GeometryNodeRealizeInstances":continue
                upstream=link.from_socket
                group.links.remove(link)
                node=group.nodes.new("GeometryNodeRealizeInstances")
                node.location.x=nd.location.x-188
                node.location.y=nd.location.y
                group.links.new(upstream,node.inputs["Geometry"])
                group.links.new(node.outputs["Geometry"],socket)
                changed+=1
    if changed:
        bpy.context.view_layer.update()
    return changed
