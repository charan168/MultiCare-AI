export function classify({features, trees}, values) {
  const x = features.map(([key, option]) => option === undefined
    ? Math.fround(values[key]) : Number(values[key] === option))
  let total = 0
  for (const tree of trees) {
    let node = tree[0]
    while (node.length > 1) {
      const [feature, threshold, left, right] = node
      node = tree[x[feature] <= threshold ? left : right]
    }
    total += node[0]
  }
  const score = total / trees.length
  return {score, prediction: Number(score > 0.5)}
}
