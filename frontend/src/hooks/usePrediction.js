import { useState, useCallback } from "react";
import { fetchPrediction } from "../api";

export function usePrediction() {
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const predict = useCallback(async (params) => {
    setLoading(true);
    setError(null);
    try {
      const result = await fetchPrediction(params);
      setPrediction(result);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  return { prediction, loading, error, predict };
}
