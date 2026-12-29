import React, { useEffect, useRef, useState } from "react";
import Accordion from "../sub/Accordion";
import axios from "axios";
import Plot from "react-plotly.js";
import { NodeData, EdgeData } from "../../types";
import { API_BASE_URL } from "../../config";

interface AdjacencyProps {
  isDataUploaded: boolean;
  filename: string | undefined;
  graphData: {
    nodes: NodeData[];
    edges: EdgeData[];
    core_indices: number[];
  };
  threshold: number;
  method: string | null;
}

const AdjacencyMatrixHeatmap: React.FC<AdjacencyProps> = ({
  isDataUploaded,
  filename,
  graphData,
  threshold,
  method,
}) => {
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [isAccordionOpen] = useState<boolean>(true);
  const containerRef = useRef<HTMLDivElement>(null);
  const [plotData, setPlotData] = useState<any>(null);

  const fetchData = async () => {
    if (!isDataUploaded || !filename) {
      setLoading(false);
      return;
    }
    try {
      setLoading(true);
      setError(null);
      const res = await axios.get(
        `${API_BASE_URL}/graph/adjacency-init/?filename=${encodeURIComponent(filename)}`
      );
      const plot = JSON.parse(res.data);
      setPlotData(plot);
    } catch (err) {
      console.error(err);
      setError("Failed to load heatmap.");
    } finally {
      setLoading(false);
    }
  };

  const updateData = async () => {
    if (!isDataUploaded || !graphData.nodes.length) return;
    const data = { graphData, threshold };
    try {
      setError(null);
      const response = await axios.post(
        `${API_BASE_URL}/graph/adjacency-update/`,
        data,
        {
          headers: {
            "Content-Type": "application/json",
          },
        }
      );
      const plot = JSON.parse(response.data);
      setPlotData(plot);
    } catch (err) {
      console.error(err);
      setError("Failed to load heatmap.");
    }
  };

  useEffect(() => {
    fetchData();
  }, [isDataUploaded, filename]);

  useEffect(() => {
    updateData();
  }, [graphData, method, threshold, isAccordionOpen]);

  if (!isDataUploaded) {
    return (
      <Accordion title="Adjacency Matrix Heatmap" isOpen={isAccordionOpen}>
        <p style={{ color: "#666", fontSize: "13px" }}>
          Import or load a graph dataset to view the adjacency matrix.
        </p>
      </Accordion>
    );
  }
  if (loading) return <div>Loading...</div>;
  if (error) return <div>{error}</div>;

  return (
    <Accordion title="Adjacency Matrix Heatmap" isOpen={isAccordionOpen}>
      <button onClick={updateData}>Refresh Heatmap</button>
      <p>Adjacency matrix represented as a heatmap.</p>
      <p>The line shows the core-periphery boundary.</p>
      <div
        style={{
          marginTop: "8px",
          fontSize: "12px",
          color: "#555",
        }}
      >
        <p>Top-left: Core-Core Connections</p>
        <p>Bottom-right: Periphery-Periphery Connections</p>
      </div>
      <div
        ref={containerRef}
        style={{
          display: "flex",
          justifyContent: "center",
          alignItems: "center",
          width: "100%",
          height: "300px",
        }}
      >
        {plotData ? (
          <Plot
            data={plotData.data}
            layout={plotData.layout}
            frames={plotData.frames || []}
            config={plotData.config || {}}
          />
        ) : null}
      </div>
    </Accordion>
  );
};

export default AdjacencyMatrixHeatmap;
