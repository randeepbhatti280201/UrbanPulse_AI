
let urbanMap;
let searchMarker;
let trafficLayer;
let roadPredictions = [];

const TRAFFIC_LIMITS = {
    low: 500,
    medium: 1000
};

const ROAD_MATCHERS = {
    "Ferozepur Road": /ferozepur/i,
    "GT Road": /\bgt road\b|grand trunk/i,
    "Pakhowal Road": /pakhowal/i,
    "Chandigarh Road": /chandigarh/i,
    "Jalandhar Bypass": /jalandhar/i,
    "Gill Road": /\bgill\b/i,
    "Dugri Road": /dugri/i
};

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}

function getTrafficLevel(vehicles) {
    if (vehicles <= TRAFFIC_LIMITS.low) return "Low";
    if (vehicles <= TRAFFIC_LIMITS.medium) return "Medium";
    return "High";
}

function getTrafficColor(level) {
    const value = String(level || "").toLowerCase();

    if (value.includes("low")) return "#00c853";
    if (value.includes("medium")) return "#ffea00";
    if (value.includes("high")) return "#ff1744";

    return "#ffea00";
}

function addMapDesign() {
    if (document.getElementById("traffic-map-design")) return;

    const style = document.createElement("style");
    style.id = "traffic-map-design";
    style.textContent = `
        .traffic-legend {
            display:flex;
            justify-content:flex-end;
            gap:18px;
            flex-wrap:wrap;
            padding:13px;
            margin:12px 0;
            background:#fff;
            border:1px solid #e5e7eb;
            border-radius:10px;
            font-size:13px;
        }
        .traffic-legend span {
            display:flex;
            align-items:center;
            gap:6px;
        }
        .traffic-dot {
            width:11px;
            height:11px;
            border-radius:50%;
            display:inline-block;
        }
        .traffic-road-label {
            background:white;
            border:1px solid #ddd;
            border-radius:5px;
            padding:3px 6px;
            font-weight:600;
            color:#253344;
            box-shadow:0 1px 4px #0002;
        }
        .traffic-popup {
            min-width:165px;
            line-height:1.7;
            color:#253344;
        }
        .traffic-level {
            display:inline-block;
            padding:1px 8px;
            border-radius:5px;
            color:white;
            font-weight:600;
        }
        .traffic-summary {
            display:grid;
            grid-template-columns:repeat(4,minmax(0,1fr));
            gap:12px;
            margin-top:18px;
        }
        .traffic-summary-card {
            padding:16px 12px;
            border-radius:10px;
            text-align:center;
            background:#f0f7fa;
            border:1px solid #e5e7eb;
        }
        .traffic-summary-card strong {
            display:block;
            font-size:21px;
            margin-bottom:4px;
        }
        .traffic-summary-card small {
            color:#526171;
        }
        .traffic-status {
            font-size:13px;
            margin:10px 0;
            color:#526171;
        }
        @media(max-width:650px) {
            .traffic-summary {grid-template-columns:repeat(2,1fr);}
            .traffic-legend {justify-content:center;}
        }
    `;

    document.head.appendChild(style);

    const frame = document.querySelector(".map-frame");

    const legend = document.createElement("div");
    legend.className = "traffic-legend";
    legend.innerHTML = `
        <span><i class="traffic-dot" style="background:#00c853"></i>Low Traffic</span>
        <span><i class="traffic-dot" style="background:#ffea00"></i>Medium Traffic</span>
        <span><i class="traffic-dot" style="background:#ff1744"></i>High Traffic</span>
    `;

    frame.parentNode.insertBefore(legend, frame);

    const summary = document.createElement("div");
    summary.id = "traffic-summary";
    summary.className = "traffic-summary";
    frame.parentNode.insertBefore(summary, frame.nextSibling);

    const status = document.createElement("p");
    status.id = "traffic-status";
    status.className = "traffic-status";
    summary.parentNode.insertBefore(status, summary.nextSibling);

    status.textContent = "Loading experimental traffic predictions...";
}

async function getRoadPredictions() {
    const response = await fetch("/traffic/locations");

    if (!response.ok) {
        throw new Error("Could not load Ludhiana roads.");
    }

    const data = await response.json();
    const roads = data.locations || [];

    roadPredictions = [];

    for (const road of roads) {
        try {
            const predictionResponse = await fetch("/traffic/predict", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({
                    location_id: road.id,
                    prediction_time: new Date().toISOString(),
                    temperature_c: 25,
                    rain_1h_mm: 0,
                    weather: "Clear"
                })
            });

            if (!predictionResponse.ok) {
                throw new Error("Prediction unavailable");
            }

            const result = await predictionResponse.json();
            const vehicles = Number(result.predicted_vehicles_per_hour);

            if (!Number.isFinite(vehicles)) {
                throw new Error("Invalid prediction value");
            }

            roadPredictions.push({
                road: road,
                vehicles: vehicles,
                level: getTrafficLevel(vehicles)
            });

        } catch (error) {
            roadPredictions.push({
                road: road,
                error: error.message
            });
        }
    }

    updateTrafficSummary();
}

function updateTrafficSummary() {
    const summary = document.getElementById("traffic-summary");
    if (!summary) return;

    const low = roadPredictions.filter(r => r.level === "Low").length;
    const medium = roadPredictions.filter(r => r.level === "Medium").length;
    const high = roadPredictions.filter(r => r.level === "High").length;

    summary.innerHTML = `
        <div class="traffic-summary-card">
            <strong>📍 ${roadPredictions.length}</strong>
            <small>Ludhiana Roads</small>
        </div>
        <div class="traffic-summary-card" style="background:#e5f7e9">
            <strong style="color:#16a34a">${low} Roads</strong>
            <small>Low Traffic</small>
        </div>
        <div class="traffic-summary-card" style="background:#fff5d9">
            <strong style="color:#b88900">${medium} Roads</strong>
            <small>Medium Traffic</small>
        </div>
        <div class="traffic-summary-card" style="background:#fde8e8">
            <strong style="color:#dc2626">${high} Roads</strong>
            <small>High Traffic</small>
        </div>
    `;

    const status = document.getElementById("traffic-status");

    if (status) {
        const successful = roadPredictions.filter(r => !r.error).length;

        status.textContent =
            `${successful} of ${roadPredictions.length} road predictions loaded. ` +
            "Experimental model estimates, not live traffic. Thresholds are provisional.";
    }
}

async function drawTrafficRoads() {
    const status = document.getElementById("traffic-status");

    try {
        const query = `
[out:json][timeout:25];
way(around:18000,30.9000,75.8573)
["highway"]
["name"~"Ferozepur|GT Road|Grand Trunk|Pakhowal|Chandigarh Road|Jalandhar|Gill Road|Dugri",i];
out geom;
`;

        const servers = [
            "https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"
        ];

        let data = null;
        const cacheKey = "urbanpulse_ludhiana_road_geometry_v1";

        // Reuse saved road geometry after a page refresh.
        try {
            const cachedGeometry = localStorage.getItem(cacheKey);

            if (cachedGeometry) {
                const cachedData = JSON.parse(cachedGeometry);

                if (
                    Array.isArray(cachedData.elements) &&
                    cachedData.elements.length
                ) {
                    data = cachedData;
                }
            }
        } catch (cacheError) {
            console.warn("Saved road geometry could not be read:", cacheError);
        }

        // Download road geometry if no saved copy exists.
        if (!data) {
            for (const server of servers) {
                try {
                    const response = await fetch(
                        server + "?data=" + encodeURIComponent(query)
                    );

                    if (!response.ok) continue;

                    const freshData = await response.json();

                    if (
                        Array.isArray(freshData.elements) &&
                        freshData.elements.length
                    ) {
                        data = freshData;

                        try {
                            localStorage.setItem(
                                cacheKey,
                                JSON.stringify(freshData)
                            );
                        } catch (cacheError) {
                            console.warn(
                                "Road geometry could not be saved:",
                                cacheError
                            );
                        }

                        break;
                    }

                } catch (error) {
                    console.warn("Road server unavailable:", server);
                }
            }
        }

        if (
            !data ||
            !Array.isArray(data.elements) ||
            !data.elements.length
        ) {
            throw new Error("No road geometry returned.");
        }

        const newTrafficLayer = L.layerGroup();
        const drawnRoads = new Set();

        for (const prediction of roadPredictions) {
            if (prediction.error) continue;

            const roadName = prediction.road.name;
            const matcher = ROAD_MATCHERS[roadName];

            if (!matcher) continue;

            const matchingWays = data.elements.filter(element =>
                element.tags?.name &&
                matcher.test(element.tags.name) &&
                element.geometry?.length > 1
            );

            if (!matchingWays.length) continue;

            const color = getTrafficColor(prediction.level);

            for (const way of matchingWays) {
                const coordinates = way.geometry.map(point => [
                    point.lat,
                    point.lon
                ]);

                const popup = `
                    <div class="traffic-popup">
                        <b>${escapeHTML(roadName)}</b><br>
                        Traffic Level:
                        <span class="traffic-level"
                              style="background:${color}">
                            ${prediction.level}
                        </span><br>
                        Vehicles/hour:
                        <b>${prediction.vehicles.toFixed(1)}</b>
                        <br><small>Experimental model prediction</small>
                    </div>
                `;

                // White outline makes the coloured road stand out.
                L.polyline(coordinates, {
                    color: "#ffffff",
                    weight: 12,
                    opacity: 1
                }).addTo(newTrafficLayer);

                // Bright traffic-coloured road.
                L.polyline(coordinates, {
                    color: color,
                    weight: 8,
                    opacity: 1,
                    lineCap: "round",
                    lineJoin: "round"
                })
                .bindPopup(popup)
                .bindTooltip(escapeHTML(roadName), {
                    sticky: true,
                    className: "traffic-road-label"
                })
                .addTo(newTrafficLayer);
            }

            drawnRoads.add(roadName);
        }

        if (newTrafficLayer.getLayers().length > 0) {
            newTrafficLayer.addTo(urbanMap);

            if (trafficLayer) {
                urbanMap.removeLayer(trafficLayer);
            }

            trafficLayer = newTrafficLayer;

        } else {
            throw new Error("No matching Ludhiana roads were drawn.");
        }

        if (status) {
            const missing = roadPredictions
                .filter(r => !r.error && !drawnRoads.has(r.road.name))
                .map(r => r.road.name);

            if (missing.length) {
                status.textContent +=
                    " Road geometry not found for: " +
                    missing.join(", ") + ".";
            }
        }

    } catch (error) {
        if (status) {
            status.textContent +=
                " Road data unavailable. Previously drawn roads are preserved.";
        }

        console.error("Traffic road drawing:", error);
    }
}

async function initLudhianaMap(elementId) {
    const el = document.getElementById(elementId);

    if (!el || !window.L) return;

    urbanMap = L.map(elementId).setView([30.9000, 75.8573], 12);

    L.tileLayer(
        "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        {
            maxZoom: 19,
            attribution: "&copy; OpenStreetMap contributors"
        }
    ).addTo(urbanMap);

    L.marker([30.9000, 75.8573])
        .addTo(urbanMap)
        .bindPopup("<b>Ludhiana</b><br>City map centre");

    addMapDesign();

    setTimeout(() => urbanMap.invalidateSize(), 150);

    try {
        await getRoadPredictions();
        await drawTrafficRoads();

    } catch (error) {
        const status = document.getElementById("traffic-status");

        if (status) {
            status.textContent =
                "Could not load traffic predictions. Check that FastAPI is running.";
        }

        console.error(error);
    }
}

async function searchMapPlace() {
    const input = document.getElementById("road-search");

    if (!input || !input.value.trim() || !urbanMap) return;

    const q = input.value.trim() + ", Ludhiana, Punjab, India";

    try {
        const response = await fetch(
            "https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&q=" +
            encodeURIComponent(q)
        );

        const results = await response.json();

        if (!results.length) {
            alert("No matching place found. Try another road or area name.");
            return;
        }

        const place = results[0];
        const lat = Number(place.lat);
        const lon = Number(place.lon);

        urbanMap.setView([lat, lon], 16);

        if (searchMarker) urbanMap.removeLayer(searchMarker);

        searchMarker = L.marker([lat, lon])
            .addTo(urbanMap)
            .bindPopup(
                "<b>" +
                escapeHTML(place.display_name) +
                "</b><br>OpenStreetMap search result"
            )
            .openPopup();

    } catch (error) {
        alert("Map search is temporarily unavailable.");
    }
}
