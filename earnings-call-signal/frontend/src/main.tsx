import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "motion/react";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import Shell from "./components/Shell";
import { PillLink, StateCard } from "./components/primitives";
import { Navigate, useParams } from "react-router-dom";
import { useCalls } from "./api/client";
import Analyze from "./pages/Analyze";
import BriefPage from "./pages/Brief";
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

/** Links from the earlier version (/calls/<id>) open the same call on its company page. */
function OldCallLink() {
  const { callId = "" } = useParams();
  const { data: calls, isPending } = useCalls();
  if (isPending) return null;
  const call = calls?.find((c) => c.call_id === callId);
  return call ? <Navigate replace to={`/t/${call.ticker}?call=${encodeURIComponent(callId)}`} /> : <NotFound />;
}

const router = createBrowserRouter(
  [
    {
      element: <Shell />,
      children: [
        { path: "/", element: <Home /> },
        { path: "/t/:ticker", element: <BriefPage /> },
        { path: "/analyze", element: <Analyze /> },
        { path: "/calls/:callId", element: <OldCallLink /> },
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
