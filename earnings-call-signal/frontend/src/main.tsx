import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "motion/react";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import Shell from "./components/Shell";
import { PillLink, StateCard } from "./components/primitives";
import Analyze from "./pages/Analyze";
import CallReview from "./pages/CallReview";
import Company from "./pages/Company";
import Home from "./pages/Home";
import "./styles.css";

const queryClient = new QueryClient({
  defaultOptions: { queries: { refetchOnWindowFocus: false } },
});

function NotFound() {
  return (
    <div className="px-6 pt-24">
      <StateCard title="Page not found" action={<PillLink to="/">Go to the home page</PillLink>}>
        That address isn't part of the Review Copilot.
      </StateCard>
    </div>
  );
}

const router = createBrowserRouter(
  [
    {
      element: <Shell />,
      children: [
        { path: "/", element: <Home /> },
        { path: "/t/:ticker", element: <Company /> },
        { path: "/analyze", element: <Analyze /> },
        { path: "/calls/:callId", element: <CallReview /> },
        { path: "*", element: <NotFound /> },
      ],
    },
  ],
  { basename: "/app" },
);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      {/* "user": transform animations switch off when the OS asks for reduced motion. */}
      <MotionConfig reducedMotion="user">
        <RouterProvider router={router} />
      </MotionConfig>
    </QueryClientProvider>
  </StrictMode>,
);
