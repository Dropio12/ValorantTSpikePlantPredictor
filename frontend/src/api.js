const BASE_URL = "http://localhost:8000";

export async function fetchPrediction({ map, rounds, tScore, ctScore, tLoadoutTotal }) {
  const res = await fetch(`${BASE_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      map,
      rounds,
      t_score: tScore,
      ct_score: ctScore,
      t_loadout_total: tLoadoutTotal,
    }),
  });
  if (!res.ok) throw new Error(`API error ${res.status}`);
  return res.json();
}
