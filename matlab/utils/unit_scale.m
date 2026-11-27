function y = unit_scale(x)
    x = x(:)';
    m = max(x);
    if ~(m > 0) || ~isfinite(m)
        y = zeros(size(x));
        return;
    end
    y = max(0, min(1, x / m));
end
