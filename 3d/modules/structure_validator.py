import re
from typing import List, Tuple

def parse_llm_response(response: str):
    """Parse LLM response to extract 3D structure, handling reasoning text."""
    if not isinstance(response, str):
        return None

    try:
        lines = response.strip().split('\n')

        # Find where structure specification starts
        # Look for "Structure:" as the main indicator
        structure_start = -1
        for i, line in enumerate(lines):
            if 'Structure:' in line:
                structure_start = i
                break

        # Fallback: look for "Layer 1:" if no "Structure:" found
        if structure_start == -1:
            for i, line in enumerate(lines):
                # More strict check - must start with "Layer 1:"
                if line.strip().startswith('Layer 1:'):
                    structure_start = i
                    break

        if structure_start == -1:
            return None

        # Parse layers
        layers = []
        current_layer = []
        in_layer = False
        layer_num = 0

        for line in lines[structure_start:]:
            line = line.strip()

            # Skip empty lines and obvious reasoning/explanation lines
            if not line or line.startswith('Note:') or line.startswith('Reasoning:') or line.startswith('Explanation:'):
                continue

            # Check for layer header (e.g., "Layer 1:", "Layer 2:")
            if line.startswith('Layer '):
                # Extract layer number to ensure proper ordering
                match = re.match(r'Layer\s+(\d+)', line)
                if match:
                    new_layer_num = int(match.group(1))
                    # Only process if it's the expected next layer
                    if new_layer_num == layer_num + 1 or (new_layer_num == 1 and layer_num == 0):
                        if current_layer:
                            layers.append(current_layer)
                            current_layer = []
                        in_layer = True
                        layer_num = new_layer_num
                    else:
                        # Stop if we encounter an out-of-order layer
                        break
            elif in_layer and line:
                # Stop parsing if we hit reasoning text after structure
                reasoning_indicators = ['therefore', 'because', 'since', 'thus', 'hence',
                                        'reasoning:', 'explanation:', 'note:', 'this means',
                                        'this structure', 'the structure', 'i chose', 'i created']
                if any(indicator in line.lower() for indicator in reasoning_indicators):
                    # We've likely hit reasoning text, stop parsing
                    break

                # Try to parse row - handle multiple formats
                try:
                    # Skip lines that are clearly not data rows
                    if len(line) > 100:  # Likely explanation text
                        continue

                    # Handle different separator formats
                    if ',' in line:
                        # Comma-separated: "1,0,1,0,0,0,0,0,0" or "1, 0, 1, 0"
                        parts = [x.strip() for x in line.split(',')]
                    elif '|' in line:
                        # Pipe-separated: "1|0|1|0|0|0|0|0|0"
                        parts = [x.strip() for x in line.split('|')]
                    elif any(c in line for c in ['[', ']']):
                        # List format: "[1 0 1 0 0 0 0 0 0]" or "[1, 0, 1, 0]"
                        line = line.strip('[]')
                        if ',' in line:
                            parts = [x.strip() for x in line.split(',')]
                        else:
                            parts = line.split()
                    else:
                        # Space-separated (original format): "1 0 1 0 0 0 0 0 0"
                        parts = line.split()

                    # Convert to integers - must all be 0 or 1
                    row = []
                    for x in parts:
                        if x.strip():
                            val = int(x)
                            if val not in [0, 1]:
                                # Not a binary value, skip this line
                                break
                            row.append(val)

                    if row and len(row) > 0:  # Valid non-empty row
                        current_layer.append(row)
                except:
                    # If parsing fails, skip this line
                    pass

        # Don't forget last layer
        if current_layer:
            layers.append(current_layer)

        if layers:
            return layers

    except Exception as e:
        print(f"Error parsing response: {e}")

    return None

def validate_structure(layers, max_height, observation) -> Tuple[bool, List[str]]:
    """ check whether structure matches physics rules. """
    issues = []

    # 1. Layer 1 shouldn't be empty
    empty_flag = True
    for r in range(len(layers[0])):
        if 1 in layers[0][r]:
            empty_flag = False
            break
    if empty_flag:
        issues.append("Bottom layer empty")

    # 2. Layer count
    if len(layers) > max_height:
        issues.append("Too many layers")

    # 3. Physical support
    combined = layers[0]
    for z in range(1, len(layers)):
        current = layers[z]
        below = layers[z - 1]
        # Every block in current layer must have at least one block below it
        for r in range(len(current)):
            for c in range(len(current[r])):
                combined[r][c] = combined[r][c] + current[r][c]
                if current[r][c] == 1 and below[r][c] != 1:
                    issues.append(f"Floating blocks in layer {z+1}")

    # 4. Matches observation:
    #   observation[r][c] == 1 -> combined[r][c] >= 1;
    #   observation[r][c] == 0 -> combined[r][c] == 0
    for r in range(len(combined)):
        for c in range(len(combined[r])):
            if observation[r][c] == 1 and combined[r][c] == 0:
                issues.append("Missing blocks required by observation")
            elif observation[r][c] == 0 and combined[r][c] >= 1:
                issues.append("Unnecessary blocks violating observation")


    return len(issues)==0, issues


def main():
    a = """
Let's assume the structure has the following layers:

- Layer 1 (Bottom layer): 1 block at position (0,0)
- Layer 2 (Middle layer): 1 block at position (0,0) and 1 block at position (2,2)
- Layer 3 (Top layer): 1 block at position (0,0), 1 block at position (2,2), and 1 block at position (1,1)

### Revising the Structure

To satisfy the constraints, we need to revise the structure.

- Remove the top layer (Layer 3) as it exceeds the maximum height of 2 layers.
- Add a new layer (Layer 4) with 1 block at position (0,0), 1 block at position (2,2), and 1 block at position (0,1) to support the blocks in Layer 1.
- Adjust Layer 1 to contain blocks and support the blocks in Layer 2.

### Corrected Structure

```python
Structure:
Layer 1:
0 0 1
0 0 0
1 0 1

Layer 2:
1 0 0
0 0 0
0 0 1

Layer 3:
1 0 0
0 0 0
0 0 0
```

This corrected structure meets all the specified constraints and satisfies the observations provided.

### Final Answer

The final corrected 3D structure is provided above, following the required format and constraints.
[DEBUG] response text:  I'll guide you through the process step by step.

First, let's analyze the top view. There are no blocks at the top, but there is a block at the bottom. The observation is 0 0 1.

```python
Layer 1:
  1 0 1
  0 0 0
  1 0 1
```

Next, let's check the constraints:

1. Layer 1 should contain blocks, not be all zeros. It's not, so we need to revise it.
2. Blocks must be supported from below (a block at height h requires a block at height h-1 in the same position). Since Layer 1 is the bottom layer, we need to place blocks below it.
3. Do not add unnecessary empty layers at the bottom or top. We've revised Layer 1 to contain blocks, so we don't need to add more.
4. Layers are numbered from bottom (Layer 1) to top (Layer N). We've revised Layer 1 to 1 0 1.

Now, let's analyze the bottom view. There are no blocks at the bottom, so Layer 2 should contain blocks. The observation is 0 0 0.

```python
Layer 2:
  0 0 0
```

Next, let's check the constraints:

1. Layer 2 should contain blocks, not be all zeros. It's not, so we need to revise it.
2. Blocks must be supported from below (a block at height h requires a block at height h-1 in the same position). Since Layer 2 is the bottom layer, we need to place blocks below it.

To revise Layer 2, we need to place blocks at the bottom position. The observation is 1 0 0.

```python
Layer 2:
  1 0 0
```

Now, let's analyze the middle layer. There are no blocks at the middle position, so we need to revise it.

Layer 3 (top layer):

```python
Layer 3:
  1 0 0
  0 0 0
  0 0 1
```

"""
    b = parse_llm_response(a)
    print('return type:', type(b))
    print('return value:')
    for layer in b:
        print('\nlayer:')
        for row in layer:
            print(row)

    print(validate_structure(b, 2))

if __name__ == '__main__':
    main()