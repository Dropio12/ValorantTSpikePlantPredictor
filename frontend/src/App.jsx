import { useReducer, useState } from "react";
import MapSelector from "./components/MapSelector";
import RoundInput from "./components/RoundInput";
import ProbabilityBars from "./components/ProbabilityBars";
import HistoryLog from "./components/HistoryLog";
import { usePrediction } from "./hooks/usePrediction";

const initialState = {
  phase: "selecting_map",  // "selecting_map" | "in_game"
  map: null,
  validSites: [],
  rounds: [],              // [{site, outcome, had_plant, first_kill_time_ms}]
  tScore: 0,
  ctScore: 0,
};

function reducer(state, action) {
  switch (action.type) {
    case "SET_MAP":
      return { ...initialState, phase: "in_game", map: action.map, validSites: action.validSites };
    case "ADD_ROUND": {
      const round = action.round;
      const newTScore = state.tScore + (round.outcome === "T" ? 1 : 0);
      const newCtScore = state.ctScore + (round.outcome === "CT" ? 1 : 0);
      return { ...state, rounds: [...state.rounds, round], tScore: newTScore, ctScore: newCtScore };
    }
    case "RESET_HALF":
      return { ...state, rounds: [], tScore: state.tScore, ctScore: state.ctScore };
    case "RESET_GAME":
      return { ...initialState };
    default:
      return state;
  }
}

export default function App() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const [tLoadout, setTLoadout] = useState(22500);
  const { prediction, loading, error, predict } = usePrediction();

  function handleMapSelect(map, validSites) {
    dispatch({ type: "SET_MAP", map, validSites });
  }

  async function handleRoundConfirm(round) {
    dispatch({ type: "ADD_ROUND", round });

    const updatedRounds = [...state.rounds, round];
    const newTScore = state.tScore + (round.outcome === "T" ? 1 : 0);
    const newCtScore = state.ctScore + (round.outcome === "CT" ? 1 : 0);

    await predict({
      map: state.map,
      rounds: updatedRounds.map((r) => ({
        site: r.site,
        outcome: r.outcome,
        had_plant: r.had_plant,
        first_kill_time_ms: r.first_kill_time_ms ?? null,
      })),
      tScore: newTScore,
      ctScore: newCtScore,
      tLoadoutTotal: tLoadout,
    });
  }

  if (state.phase === "selecting_map") {
    return <MapSelector onSelect={handleMapSelect} />;
  }

  const roundNum = state.tScore + state.ctScore + 1;
  const half = roundNum <= 12 ? 1 : 2;

  return (
    <div className="min-h-screen flex flex-col items-center py-8 px-4">
      {/* Header */}
      <div className="w-full max-w-sm flex items-center justify-between mb-6">
        <div>
          <h1 className="text-lg font-bold text-white tracking-tight">ValoT</h1>
          <p className="text-xs text-gray-500 capitalize">
            {state.map} · Half {half} · Round {roundNum}
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span className="text-sm font-mono text-green-400 font-bold">{state.tScore}</span>
          <span className="text-xs text-gray-600">–</span>
          <span className="text-sm font-mono text-gray-400 font-bold">{state.ctScore}</span>
          <button
            onClick={() => dispatch({ type: "RESET_GAME" })}
            className="ml-3 text-xs text-gray-600 hover:text-gray-400 border border-gray-700 rounded px-2 py-1 transition-colors"
          >
            ← map
          </button>
        </div>
      </div>

      <div className="w-full max-w-sm space-y-4">
        {/* Prediction display */}
        <ProbabilityBars
          prediction={prediction}
          validSites={prediction?.valid_sites ?? state.validSites}
          loading={loading}
        />

        {/* Round history */}
        <HistoryLog rounds={state.rounds} />

        {/* Halftime reset */}
        {roundNum === 13 && (
          <div className="bg-yellow-500/10 border border-yellow-500/30 rounded-lg px-4 py-3 flex items-center justify-between">
            <span className="text-xs text-yellow-400">Halftime — reset round history?</span>
            <button
              onClick={() => dispatch({ type: "RESET_HALF" })}
              className="text-xs text-yellow-400 hover:text-yellow-300 font-semibold"
            >
              Reset
            </button>
          </div>
        )}

        {/* Error */}
        {error && (
          <div className="bg-red-500/10 border border-red-500/30 rounded-lg px-4 py-3 text-xs text-red-400">
            {error === "API error 503" ? "Model not loaded — run the training pipeline first." : error}
          </div>
        )}

        {/* Round input */}
        <RoundInput
          validSites={state.validSites}
          onConfirm={handleRoundConfirm}
          loading={loading}
          tLoadout={tLoadout}
          onLoadoutChange={setTLoadout}
        />
      </div>
    </div>
  );
}
