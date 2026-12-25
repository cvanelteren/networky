import { strict as assert } from 'node:assert'
import { evaluate } from '../src/lib/metrics'
import { graphs } from '../src/lib/data'
import { fit } from '../src/lib/graph'
import { catalog } from '../src/lib/catalog'
const path = {
  id: 'path',
  name: 'path',
  labels: ['0', '1', '2', '3'],
  edges: [
    [0, 1],
    [1, 2],
    [2, 3],
  ],
  scores: [],
  positions: {},
  groups: [],
}
const metric = evaluate(path)
assert.deepEqual(
  metric([
    [0, 0],
    [1, 0],
    [2, 0],
    [3, 0],
  ]),
  ['0.000', '0', '180.0°'],
)
assert.equal(
  metric([
    [0, 0],
    [1, 1],
    [1, 0],
    [0, 1],
  ])[1],
  '1',
)
assert.equal(
  metric(
    [
      [2, 0],
      [6, 0],
      [0, 0],
      [4, 0],
    ],
    true,
  )[1],
  '1',
)
assert.equal(
  metric(
    [
      [0, 0],
      [2, 0],
      [1, 0],
      [3, 0],
    ],
    true,
  )[1],
  '1',
)
let checked = 0
for (const g of graphs) {
  const measure = evaluate(g)
  for (const { id } of catalog) {
    const p = fit(g.positions[id], 540, 310, 26)
    const values = measure(p, id === 'arc_layout')
    assert.deepEqual(
      values,
      measure(
        p.map(([x, y]) => [x * 2 + 30, 50 - y * 2]),
        id === 'arc_layout',
      ),
      g.id + id,
    )
    const [stress, cross, angle] = values.map(parseFloat)
    assert(stress >= 0 && stress <= 1 && cross >= 0 && angle >= 0 && angle <= 180)
    checked++
  }
}
console.log('Validated metric invariance and bounds for', checked, 'layouts')
