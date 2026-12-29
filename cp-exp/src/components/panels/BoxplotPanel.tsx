import React, { useEffect, useRef, useState } from "react";
import Accordion from "../sub/Accordion";
import axios from "axios";
import Plot from "react-plotly.js";
import { NodeData, EdgeData } from "../../types";
import { API_BASE_URL } from "../../config";

interface BoxplotProps {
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

const CentralityBox: React.FC<BoxplotProps> = ({
  isDataUploaded,
  graphData,
  threshold,
  method,
}) => {
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [isAccordionOpen] = useState<boolean>(true);
  const containerRef = useRef<HTMLDivElement>(null);
  const [plotData, setPlotData] = useState<any>(null);

  const updateData = async () => {
    if (!isDataUploaded || !graphData.nodes.length) {
      setLoading(false);
      return;
    }
    const data = { graphData, threshold };
    try {
      setError(null);
      const response = await axios.post(
        `${API_BASE_URL}/graph/centrality_box/`,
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
      setError("Failed to load boxplot.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    updateData();
  }, [graphData, method, threshold, isAccordionOpen, isDataUploaded]);

  if (!isDataUploaded) {
    return (
      <Accordion title="Closeness Centrality Boxplot" isOpen={isAccordionOpen}>
        <p style={{ color: "#666", fontSize: "13px" }}>
          Import or load a graph dataset to view closeness centrality.
        </p>
      </Accordion>
    );
  }
  if (loading) return <div>Loading...</div>;
  if (error) return <div>{error}</div>;

  return (
    <Accordion title="Closeness Centrality Boxplot" isOpen={isAccordionOpen}>
      <button onClick={updateData}>Refresh Boxplot</button>
      <p>Closeness centrality: core vs periphery.</p>
      <p>Dashed line: overall average.</p>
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

export default CentralityBox;
