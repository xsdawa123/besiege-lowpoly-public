# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Construct the bare XML layout from field definitions, without a sample save."""
from xml.etree import ElementTree as ET

def template():
    root=ET.Element('Machine',version='1',bsgVersion='1.4',name='template')
    g=ET.SubElement(root,'Global')
    ET.SubElement(g,'Position',x='0',y='0',z='0')
    ET.SubElement(g,'Rotation',x='0',y='0',z='0',w='1')
    ET.SubElement(ET.SubElement(root,'Data'),'StringArray',key='requiredMods')
    blocks=ET.SubElement(root,'Blocks')
    for i in (71,72,73):
        b=ET.SubElement(blocks,'Block',id=str(i))
        tr=ET.SubElement(b,'Transform')
        for k in ('Position','Rotation','Scale'):
            ET.SubElement(tr,k)
        data=ET.SubElement(b,'Data')
        def field(tag,key,value=None):
            node=ET.SubElement(data,tag,key=key)
            node.text=value
            return node
        if i==72:
            for k in ('bmt-TransformHolder','start','end'):
                field('String',k)
        if i==73:
            field('Integer','bmt-version','2')
            field('Integer','bmt-surfMat','0')
            for k in ('painted','aero','hasColliders'):
                field('Boolean','bmt-'+k,'False')
            field('Single','bmt-custom-mass','1E-07')
            field('Single','bmt-tint','1')
            hue=field('Color','bmt-hue')
            for ch,num in zip('RGB',('0.5','0.2','0.2')):
                ET.SubElement(hue,ch).text=num
            for k,v in [('sat','0.6'),('lum','0.5'),('thickness','10')]:
                field('Single','bmt-'+k,v)
            field('Boolean','bmt-changemass','False')
            field('Single','bmt-mass','2')
            field('String','bmt-TransformHolder')
            field('String','edges')
            field('Integer','materialIndex','2')
    return ET.ElementTree(root)
