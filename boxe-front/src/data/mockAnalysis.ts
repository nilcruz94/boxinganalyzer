export const mockAnalysis = {
  id: "mock-001",
  videoName: "sparring_teste.mp4",
  duration: 42,
  summary: {
    jabs: 18,
    crosses: 9,
    hooks: 6,
    uppercuts: 2,
  },
  events: [
    { time: 3.2, type: "jab", confidence: 0.91 },
    { time: 5.8, type: "cross", confidence: 0.87 },
    { time: 9.1, type: "hook", confidence: 0.84 },
    { time: 15.4, type: "jab", confidence: 0.89 },
    { time: 21.7, type: "uppercut", confidence: 0.78 },
  ],
};