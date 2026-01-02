import os
import xml.etree.ElementTree as ET
from pathlib import Path


def create_grid_network(width: int = 5, height: int = 5, block_size: int = 100) -> str:
    net_file = "./sumo_configs/grid_network.net.xml"
    os.makedirs(os.path.dirname(net_file), exist_ok=True)
    
    root = ET.Element('net')
    root.set('version', '1.0')
    junctions = {}
    for i in range(height):
        for j in range(width):
            junction_id = f"j_{i}_{j}"
            junctions[(i, j)] = junction_id
            
            junction = ET.SubElement(root, 'junction')
            junction.set('id', junction_id)
            junction.set('type', 'traffic_light')
            junction.set('x', str(j * block_size))
            junction.set('y', str(i * block_size))
    
    edge_id_counter = 0
    for i in range(height):
        for j in range(width):
            if j < width - 1:
                edge = ET.SubElement(root, 'edge')
                edge.set('id', f"e_{edge_id_counter}")
                edge.set('from', junctions[(i, j)])
                edge.set('to', junctions[(i, j + 1)])
                edge.set('type', 'street')
                edge_id_counter += 1
                
                edge = ET.SubElement(root, 'edge')
                edge.set('id', f"e_{edge_id_counter}")
                edge.set('from', junctions[(i, j + 1)])
                edge.set('to', junctions[(i, j)])
                edge.set('type', 'street')
                edge_id_counter += 1
            
            if i < height - 1:
                edge = ET.SubElement(root, 'edge')
                edge.set('id', f"e_{edge_id_counter}")
                edge.set('from', junctions[(i, j)])
                edge.set('to', junctions[(i + 1, j)])
                edge.set('type', 'street')
                edge_id_counter += 1
                
                edge = ET.SubElement(root, 'edge')
                edge.set('id', f"e_{edge_id_counter}")
                edge.set('from', junctions[(i + 1, j)])
                edge.set('to', junctions[(i, j)])
                edge.set('type', 'street')
                edge_id_counter += 1
    
    tree = ET.ElementTree(root)
    tree.write(net_file, encoding='utf-8', xml_declaration=True)
    print(f"Network file created: {net_file}")
    
    return net_file


def create_sumo_config(
    net_file: str,
    output_file: str = "./sumo_configs/default.sumocfg"
) -> str:
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    root = ET.Element('configuration')
    input_elem = ET.SubElement(root, 'input')
    net = ET.SubElement(input_elem, 'net-file')
    net.set('value', net_file)
    processing = ET.SubElement(root, 'processing')
    time = ET.SubElement(processing, 'time-to-teleport')
    time.set('value', '600')
    output = ET.SubElement(root, 'output')
    summary = ET.SubElement(output, 'summary-output')
    summary.set('value', 'output/summary.xml')
    
    tree = ET.ElementTree(root)
    tree.write(output_file, encoding='utf-8', xml_declaration=True)
    print(f"SUMO config created: {output_file}")
    
    return output_file


def create_demo_config():
    print("Creating SUMO configuration files...")
    net_file = create_grid_network(width=4, height=4, block_size=100)
    config_file = create_sumo_config(net_file)
    os.makedirs("output", exist_ok=True)
    
    print("Configuration files created successfully!")
    print(f"Network file: {net_file}")
    print(f"Config file: {config_file}")


if __name__ == "__main__":
    create_demo_config()
